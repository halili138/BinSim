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

import numpy as np
from pyscf import ao2mo
from pyscf.fci import cistring
from pyscf.fci.addons import _unpack_nelec

from . import _numpy_helper as lib
from . import direct_spin1
# BinSim: inject the reference or optimized library for the paper timings.


TOTIRREPS = 8

# Note eri is NOT the 2e hamiltonian matrix, the 2e hamiltonian is
# h2e = eri_{pq,rs} p^+ q r^+ s
#     = (pq|rs) p^+ r^+ s q - (pq|rs) \delta_{qr} p^+ s
# so eri is defined as
#       eri_{pq,rs} = (pq|rs) - (1/Nelec) \sum_q (pq|qs)
# to restore the symmetry between pq and rs,
#       eri_{pq,rs} = (pq|rs) - (.5/Nelec) [\sum_q (pq|qs) + \sum_p (pq|rp)]
# Please refer to the treatment in direct_spin1.absorb_h1e


def contract_2e(eri, fcivec, norb, nelec, link_index=None, orbsym=None, wfnsym=0, *, libfci):
    if orbsym is None:
        return direct_spin1.contract_2e(eri, fcivec, norb, nelec, link_index)

    eri = ao2mo.restore(4, eri, norb)
    neleca, nelecb = _unpack_nelec(nelec)
    link_indexa, link_indexb = direct_spin1._unpack(norb, nelec, link_index)
    na, nlinka = link_indexa.shape[:2]
    nb, nlinkb = link_indexb.shape[:2]

    eri_irs, rank_eri, irrep_eri = reorder_eri(eri, norb, orbsym)
    strsa = cistring.gen_strings4orblist(range(norb), neleca)
    aidx, link_indexa = gen_str_irrep(strsa, orbsym, link_indexa, rank_eri, irrep_eri)
    nas = np.array([x.size for x in aidx], dtype=np.int32)
    if neleca == nelecb:
        bidx, link_indexb = aidx, link_indexa
        nbs = nas
    else:
        strsb = cistring.gen_strings4orblist(range(norb), nelecb)
        bidx, link_indexb = gen_str_irrep(strsb, orbsym, link_indexb, rank_eri, irrep_eri)
        nbs = np.array([x.size for x in bidx], dtype=np.int32)

    eri_ir_dims = np.array([x.shape[0] for x in eri_irs], dtype=np.int32)
    eri_irs = np.hstack([x.ravel() for x in eri_irs])

    wfnsym_in_d2h = wfnsym % 10
    orbsym_in_d2h = np.asarray(orbsym) % 10
    max_ir = orbsym_in_d2h.max()
    if max_ir >= 4:
        nirreps = 8
    elif max_ir >= 2:
        nirreps = 4
    elif max_ir >= 1:
        nirreps = 2
    else:
        nirreps = 1

    if fcivec.size == na * nb:
        fcivec_shape = fcivec.shape
        fcivec = fcivec.reshape((na,nb), order='C')
        ci0 = []
        for ir in range(nirreps):
            ma, mb = aidx[ir].size, bidx[wfnsym_in_d2h ^ ir].size
            ci0.append(np.zeros((ma, mb)))
            if ma * mb > 0:
                lib.take_2d(fcivec, aidx[ir], bidx[wfnsym_in_d2h ^ ir], out=ci0[ir])
        ci_size = np.array([x.size for x in ci0], dtype=np.int32)
        ci0 = np.hstack([x.ravel() for x in ci0])
    else:
        ci_size = []
        for ir in range(nirreps):
            ma, mb = aidx[ir].size, bidx[wfnsym_in_d2h ^ ir].size
            ci_size.append(ma * mb)
        ci_size = np.array(ci_size, dtype=np.int32)
        ci0 = fcivec
    ci1 = np.zeros_like(ci0)

    libfci.FCIcontract_2e_symm1(
        eri_irs.ctypes.data_as(ctypes.c_void_p),
        ci0.ctypes.data_as(ctypes.c_void_p),
        ci1.ctypes.data_as(ctypes.c_void_p),
        eri_ir_dims.ctypes.data_as(ctypes.c_void_p),
        ci_size.ctypes.data_as(ctypes.c_void_p),
        nas.ctypes.data_as(ctypes.c_void_p),
        nbs.ctypes.data_as(ctypes.c_void_p),
        link_indexa.ctypes.data_as(ctypes.c_void_p),
        link_indexb.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(norb), ctypes.c_int(nlinka), ctypes.c_int(nlinkb),
        ctypes.c_int(nirreps), ctypes.c_int(wfnsym_in_d2h))

    if fcivec.size == na * nb:
        ci_loc = np.append(0, np.cumsum(ci_size))
        ci1new = np.zeros_like(fcivec)
        for ir in range(nirreps):
            if ci_size[ir] > 0:
                ma, mb = aidx[ir].size, bidx[wfnsym_in_d2h ^ ir].size
                buf = ci1[ci_loc[ir]:ci_loc[ir+1]].reshape(ma, mb)
                lib.takebak_2d(ci1new, buf, aidx[ir], bidx[wfnsym_in_d2h ^ ir])
        ci1 = ci1new.reshape(fcivec_shape)
    return ci1.view(direct_spin1.FCIvector)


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


def reorder_eri(eri, norb, orbsym):
    if orbsym is None:
        return [eri], np.arange(norb), np.zeros(norb,dtype=np.int32)

    # % 10 to map irrep IDs of Dooh or Coov, etc. to irreps of D2h, C2v
    orbsym = np.asarray(orbsym) % 10

    # irrep of (ij| pair
    trilirrep = (orbsym[:,None] ^ orbsym)[np.tril_indices(norb)]
    # and the number of occurrences for each irrep
    dimirrep = np.asarray(np.bincount(trilirrep), dtype=np.int32)
    # we sort the irreps of (ij| pair, to group the pairs which have same irreps
    # "order" is irrep-id-sorted index. The (ij| paired is ordered that the
    # pair-id given by order[0] comes first in the sorted pair
    # "rank" is a sorted "order". Given nth (ij| pair, it returns the place(rank)
    # of the sorted pair
    old_eri_irrep = np.asarray(trilirrep, dtype=np.int32)
    rank_in_irrep = np.empty_like(old_eri_irrep)
    eri_irs = [np.zeros((0,0))] * TOTIRREPS
    for ir, nnorb in enumerate(dimirrep):
        idx = np.asarray(np.where(trilirrep == ir)[0], dtype=np.int32)
        rank_in_irrep[idx] = np.arange(nnorb, dtype=np.int32)
        eri_ir = lib.take_2d(eri, idx, idx)
        # Drop small integrals which may break symmetry?
        #eri_ir[abs(eri_ir) < 1e-13] = 0
        eri_irs[ir] = eri_ir
    return eri_irs, rank_in_irrep, old_eri_irrep


def argsort_strs_by_irrep(strs, orbsym):
    airreps = _gen_strs_irrep(strs, orbsym)
    aidx = [np.zeros(0,dtype=np.int32)] * TOTIRREPS
    for ir in range(TOTIRREPS):
        aidx[ir] = np.where(airreps == ir)[0]
    return aidx


def gen_str_irrep(strs, orbsym, link_index, rank_eri, irrep_eri):
    aidx = argsort_strs_by_irrep(strs, orbsym)
    na = len(strs)
    rank = np.zeros(na, dtype=np.int32)
    for idx in aidx:
        if idx.size > 0:
            rank[idx] = np.arange(idx.size, dtype=np.int32)

    link_index = link_index.copy()
    link_index[:,:,2] = rank[link_index[:,:,2]]
    link_index[:,:,1] = irrep_eri[link_index[:,:,0]]
    link_index[:,:,0] = rank_eri[link_index[:,:,0]]

    link_index = link_index.take(np.hstack(aidx), axis=0)
    return aidx, link_index
