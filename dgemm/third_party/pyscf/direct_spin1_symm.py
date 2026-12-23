#!/usr/bin/env python
# Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
# Extracted from PySCF 2.8.0 fci/direct_spin1_symm.py.


import ctypes
import math
from pathlib import Path

import numpy as np
from pyscf import ao2mo
from pyscf.fci import cistring
from pyscf.fci.addons import _unpack_nelec

# The CASSCF adapter also works without a local build. In that case call
# the same C entry directly, bypassing the upstream rectangular CI wrapper.
if (Path(__file__).parent / "build/libpyscf_fci.so").is_file():
    from . import direct_spin1
    from ._library import libfci
else:
    from pyscf.fci import direct_spin1
    libfci = direct_spin1.libfci


TOTIRREPS = 8

# Note eri is NOT the 2e hamiltonian matrix, the 2e hamiltonian is
# h2e = eri_{pq,rs} p^+ q r^+ s
#     = (pq|rs) p^+ r^+ s q - (pq|rs) \delta_{qr} p^+ s
# so eri is defined as
#       eri_{pq,rs} = (pq|rs) - (1/Nelec) \sum_q (pq|qs)
# to restore the symmetry between pq and rs,
#       eri_{pq,rs} = (pq|rs) - (.5/Nelec) [\sum_q (pq|qs) + \sum_p (pq|rp)]
# Please refer to the treatment in direct_spin1.absorb_h1e


def contract_2e(eri, fcivec, norb, nelec, link_index=None, orbsym=None, wfnsym=0):
    """Apply E_pq E_rs to a PySCF sector vector, or a rectangular CI in C1.

    With orbital labels, concatenate blocks in increasing alpha irrep g.
    Each block has beta irrep g ^ wfnsym, with beta strings varying fastest.
    """
    if orbsym is None:
        return direct_spin1.contract_2e(eri, fcivec, norb, nelec, link_index)

    links = _SymmetryLinks(norb, nelec, orbsym, wfnsym, link_index)
    return links.contract_2e(eri, fcivec)


def _check_ci(ci, size):
    if not isinstance(ci, np.ndarray) or ci.dtype != np.float64:
        raise TypeError("Expected a float64 array of packed CI coefficients")
    if ci.shape != (size,) or not ci.flags.c_contiguous or not ci.flags.aligned:
        raise ValueError(f"Expected an aligned, contiguous packed CI vector of shape ({size},)")


class _SymmetryLinks:
    """Fixed string links and orbital-pair indices. Never retain CI or ERI values."""

    def __init__(self, norb, nelec, orbsym, wfnsym, link_index=None, indices=None):
        self.norb = norb
        labels = np.asarray(orbsym)
        self.wfnsym = int(wfnsym) % 10
        if (norb < 1 or labels.shape != (norb,) or labels.dtype.kind not in "iu"
                or labels.min() < 0 or wfnsym < 0 or self.wfnsym >= TOTIRREPS):
            raise ValueError("Invalid orbital labels or target symmetry")
        labels = (labels % 10).astype(np.int32)
        if labels.max() >= TOTIRREPS:
            raise ValueError("Invalid orbital labels or target symmetry")
        self.nirreps = 1 << int(labels.max()).bit_length()
        neleca, nelecb = _unpack_nelec(nelec)
        for n in (neleca, nelecb):
            if not 0 <= n <= norb:
                raise ValueError("Invalid active electron numbers")
            if 4 * n * (norb - n + 1) * math.comb(norb, n) > np.iinfo(np.int32).max:
                raise OverflowError("PySCF FCIlinkstr_index uses 32-bit link offsets")

        if indices is None:
            aidx = argsort_strs_by_irrep(cistring.make_strings(range(norb), neleca), labels)
            bidx = aidx if neleca == nelecb else argsort_strs_by_irrep(
                cistring.make_strings(range(norb), nelecb), labels)
        else:
            aidx, bidx = indices
        self.nas = np.array([a.size for a in aidx], dtype=np.int32)
        self.nbs = np.array([b.size for b in bidx], dtype=np.int32)
        sizes = [a.size * bidx[g ^ self.wfnsym].size for g, a in enumerate(aidx)]
        self.size = sum(sizes)
        if not self.size:
            raise ValueError(f"Empty CI sector {self.wfnsym}")
        if max(sizes) > np.iinfo(np.int32).max:
            raise OverflowError("PySCF FCIcontract_2e_symm1 uses 32-bit CI block sizes")
        self.ci_size = np.asarray(sizes, dtype=np.int32)

        # Only the integrals change under orbital rotation. Store the indices
        # of diagonal ERI blocks in the order expected by FCIcontract_2e_symm1.
        pairs, rank, irrep = _pair_layout(norb, labels)
        self.eri_dims = np.array([idx.size for idx in pairs], dtype=np.int32)
        self.eri_index = None
        if self.eri_dims[0] != irrep.size:
            self.eri_index = np.concatenate([(idx[:, None] * irrep.size + idx).ravel()
                                             for idx in pairs if idx.size])
        la, lb = direct_spin1._unpack(norb, nelec, link_index)
        self.linka = _sort_links(aidx, la, rank, irrep)
        self.linkb = self.linka if neleca == nelecb else _sort_links(bidx, lb, rank, irrep)

    def contract_2e(self, eri, ci, fci=None):
        if fci is None:
            fci = libfci
        if fci is libfci and self.size > np.iinfo(np.int32).max:
            raise OverflowError("PySCF FCIcontract_2e_symm1 uses 32-bit CI offsets")
        # Even when every determinant is allowed, ci is already in block order.
        _check_ci(ci, self.size)
        eri = ao2mo.restore(4, eri, self.norb)
        if eri.dtype != np.float64:
            raise TypeError("Expected real float64 integrals")
        eri_blocks = (np.ascontiguousarray(eri) if self.eri_index is None
                      else np.take(eri, self.eri_index))
        out = np.zeros(self.size).view(direct_spin1.FCIvector)
        arrays = (eri_blocks, ci, out, self.eri_dims, self.ci_size, self.nas,
                  self.nbs, self.linka, self.linkb)
        fci.FCIcontract_2e_symm1(
            *(a.ctypes.data_as(ctypes.c_void_p) for a in arrays),
            ctypes.c_int(self.norb), ctypes.c_int(self.linka.shape[1]),
            ctypes.c_int(self.linkb.shape[1]), ctypes.c_int(self.nirreps),
            ctypes.c_int(self.wfnsym))
        return out


def _gen_strs_irrep(strs, orbsym):
    # % 10 to convert irrep_ids to irrep of D2h
    orbsym_in_d2h = np.asarray(orbsym) % 10
    irreps = np.zeros(len(strs), dtype=np.int32)
    if isinstance(strs, cistring.OIndexList):
        nocc = strs.shape[1]
        for i in range(nocc):
            irreps ^= orbsym_in_d2h[strs[:,i]]
    else:
        for i, ir in enumerate(orbsym_in_d2h):
            irreps[np.bitwise_and(strs, 1 << i) > 0] ^= ir
    return irreps


def _pair_layout(norb, labels):
    irrep = (labels[:, None] ^ labels)[np.tril_indices(norb)]
    rank = np.empty_like(irrep)
    pairs = [np.flatnonzero(irrep == g) for g in range(TOTIRREPS)]
    for idx in pairs:
        rank[idx] = np.arange(idx.size)
    return pairs, rank, irrep


def reorder_eri(eri, norb, orbsym):
    if orbsym is None:
        return [eri], np.arange(norb), np.zeros(norb, dtype=np.int32)
    pairs, rank, irrep = _pair_layout(norb, np.asarray(orbsym, dtype=np.int32) % 10)
    return [eri[np.ix_(idx, idx)] for idx in pairs], rank, irrep


def argsort_strs_by_irrep(strs, orbsym):
    airreps = _gen_strs_irrep(strs, orbsym)
    aidx = [np.zeros(0,dtype=np.int32)] * TOTIRREPS
    for ir in range(TOTIRREPS):
        aidx[ir] = np.where(airreps == ir)[0]
    return aidx


def gen_str_irrep(strs, orbsym, link_index, rank_eri, irrep_eri):
    indices = argsort_strs_by_irrep(strs, orbsym)
    return indices, _sort_links(indices, link_index, rank_eri, irrep_eri)


def _sort_links(indices, links, rank_eri, irrep_eri):
    # Convert global string and pair addresses to ranks within each irrep.
    # Sort only the link metadata, leaving the caller's link_index intact.
    order = np.concatenate(indices)
    if (links.dtype != np.int32 or links.ndim != 3 or links.shape[0] != order.size
            or links.shape[2] != 4):
        raise ValueError("Expected PySCF triangular int32 string links")
    rank = np.empty(order.size, dtype=np.int32)
    for idx in indices:
        rank[idx] = np.arange(idx.size)
    links = links.take(order, axis=0)
    links[:, :, 2] = rank[links[:, :, 2]]
    links[:, :, 1] = irrep_eri[links[:, :, 0]]
    links[:, :, 0] = rank_eri[links[:, :, 0]]
    return links
