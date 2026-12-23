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
#

# Adapted from PySCF 2.12.1 fci/direct_spin1{,_symm}.py, fci/rdm.py and
# mcscf/mc1step_symm.py.
# Keep the Abelian sector packed across CASSCF iterations and density matrices.

"""PySCF direct_spin1_symm with a one-dimensional, symmetry-allowed CI vector."""

import ctypes
from functools import cached_property
import math

import numpy as np
from pyscf import ao2mo, lib
from pyscf.fci import addons, cistring, direct_spin1, direct_spin1_symm, rdm
from pyscf.fci.addons import _unpack_nelec

from .storage import check_casscf, check_scratch


# scripts/casscf.py imports this adapter before constructing the SCF
# object, whose constructor already creates its temporary checkpoint.
check_scratch("PySCF")


class _Axis:
    def __init__(self, orbsym, nelec):
        self.norb = len(orbsym)
        self.nelec = nelec
        nlink = nelec * (self.norb - nelec + 1)
        if 4 * nlink * math.comb(self.norb, nelec) > np.iinfo(np.int32).max:
            raise OverflowError("PySCF FCIlinkstr_index uses 32-bit link offsets")
        self.strings = cistring.make_strings(range(self.norb), nelec)
        self.indices = direct_spin1_symm.argsort_strs_by_irrep(self.strings, orbsym)
        occ = cistring.gen_occslst(range(self.norb), nelec)
        self.occ = [np.ascontiguousarray(occ[idx]) for idx in self.indices]

    def density_links(self, pairs, compact=False):
        # gen_linkstr_index enumerates <source|a^+ i|intermediate>.
        # The transpose contributes to E_ia |CI> at the intermediate string.
        rank = np.empty(len(self.strings), dtype=np.int32)
        for idx in self.indices:
            rank[idx] = np.arange(idx.size)
        pair_rank = np.empty(self.norb**2, dtype=np.int32)
        shifts = np.empty_like(pair_rank)
        for shift, ids in enumerate(pairs):
            pair_rank[ids] = np.arange(ids.size)
            shifts[ids] = shift
        result = {}
        for ir, idx in enumerate(self.indices):
            links = cistring.gen_linkstr_index(range(self.norb), self.nelec, self.strings[idx])
            # Diagonal links use positions in the supplied subset. Excitations
            # already use global addresses from FCIstrs2addr.
            links[:, :self.nelec, 2] = idx[:, None]
            a, i, src, sign = links.transpose(2, 0, 1)
            pq = i * self.norb + a
            shift = shifts[pq]
            for d, ids in enumerate(pairs):
                if ids.size:
                    row, j = np.nonzero(shift == d)
                    if compact:
                        # CSR by intermediate string. A signed one-based
                        # source packs the fermionic phase into the address.
                        ptr = np.empty(idx.size + 1, dtype=np.int32)
                        ptr[0] = 0
                        np.cumsum(np.bincount(row, minlength=idx.size), out=ptr[1:])
                        tab = np.empty((row.size, 2), dtype=np.int32)
                        tab[:, 0] = pair_rank[pq[row, j]]
                        tab[:, 1] = (rank[src[row, j]] + 1) * sign[row, j]
                        result[ir, d] = ptr, tab
                    else:
                        result[ir, d] = (row.astype(np.int32), pair_rank[pq[row, j]],
                                         rank[src[row, j]], sign[row, j].astype(np.int8))
        return result


def _slice_links(links, start, stop):
    rows, pairs, src, sign = links
    lo, hi = rows.searchsorted((start, stop))
    return rows[lo:hi] - start, pairs[lo:hi], src[lo:hi], sign[lo:hi]


class _Sector:
    def __init__(self, key):
        self.key = key
        labels, nelec, self.wfnsym = key
        self.norb = len(labels)
        self.orbsym = np.asarray(labels, dtype=np.int32)
        self.alpha = _Axis(self.orbsym, nelec[0])
        self.beta = self.alpha if nelec[0] == nelec[1] else _Axis(self.orbsym, nelec[1])
        self.blocks = [(a, self.beta.indices[ir ^ self.wfnsym])
                       for ir, a in enumerate(self.alpha.indices)]
        self.size = sum(a.size * b.size for a, b in self.blocks)
        if not self.size:
            raise lib.exceptions.WfnSymmetryError(f"Empty CI sector {self.wfnsym}")
        shifts = self.orbsym[:, None] ^ self.orbsym
        self.pairs = [np.flatnonzero(shifts == ir) for ir in range(8)]

    def views(self, ci):
        if ci.size != self.size:
            raise ValueError(f"Expected {self.size} symmetry-allowed CI coefficients")
        ci = np.asarray(ci).ravel()
        offset = 0
        for a, b in self.blocks:
            end = offset + a.size * b.size
            yield ci[offset:end].reshape(a.size, b.size)
            offset = end

    def pack(self, ci):
        if np.iscomplexobj(ci):
            raise TypeError("Packed PySCF CI requires real coefficients")
        ci = np.asarray(ci)
        if ci.size == self.size:
            return np.ascontiguousarray(ci, dtype=np.float64).reshape(-1)
        full = ci.reshape(len(self.alpha.strings), len(self.beta.strings))
        packed = np.empty(self.size)
        for block, (a, b) in zip(self.views(packed), self.blocks):
            if not block.size:
                continue
            # Bound the fancy-indexing copy when importing a rectangular CI.
            rows = max(1, (2 << 20) // (b.size * full.itemsize))
            for start in range(0, a.size, rows):
                block[start:start+rows] = full[np.ix_(a[start:start+rows], b)]
        return packed

    def unpack(self, ci, shape):
        # Explicit export for rectangular references and the external Hv adapter.
        full = np.zeros((len(self.alpha.strings), len(self.beta.strings)))
        for block, (a, b) in zip(self.views(ci), self.blocks):
            full[np.ix_(a, b)] = block
        return full.reshape(shape)

    def make_hv_links(self, link_index):
        from .direct_spin1_symm import _SymmetryLinks
        return _SymmetryLinks(self.norb, self.key[1], self.orbsym, self.wfnsym,
                              link_index, (self.alpha.indices, self.beta.indices))

    @cached_property
    def hv_links(self):
        return self.make_hv_links(None)

    @cached_property
    def density_links(self):
        a = self.alpha.density_links(self.pairs)
        b = a if self.alpha is self.beta else self.beta.density_links(self.pairs)
        return a, b

    @cached_property
    def packed_density_links(self):
        a = self.alpha.density_links(self.pairs, compact=True)
        b = a if self.alpha is self.beta else self.beta.density_links(self.pairs, compact=True)
        return a, b

    @cached_property
    def packed_spin_links(self):
        from .packed_density import spin_links
        return spin_links(self)

    def intermediates(self, ci, one_body=False, spin_sum=False):
        """Yield bounded tiles of E_pq |CI>, optionally summed over spins."""
        blocks = list(self.views(ci))
        alpha, beta = self.density_links
        for d, pairs in enumerate(self.pairs):
            if not pairs.size or (one_body and d):
                continue
            # Intermediate irreps (g,h) need not belong to the CI sector.
            # The two spins reach them from different allowed CI blocks.
            for g, cb in enumerate(blocks):
                h = g ^ d ^ self.wfnsym
                ca = blocks[g ^ d]
                na, nb = cb.shape[0], ca.shape[1]
                if not na or not nb or not (ca.size or cb.size):
                    continue
                # Limit each transition buffer to ~2 MiB independent of CI size.
                step = max(1, int(math.sqrt(262144 / pairs.size)))
                for a in range(0, na, step):
                    i, p, srca, sa = _slice_links(alpha[g, d], a, a + step)
                    for b in range(0, nb, step):
                        j, q, srcb, sb = _slice_links(beta[h, d], b, b + step)
                        ta = np.zeros((min(step, na - a), min(step, nb - b), pairs.size))
                        ta[i, :, p] = ca[srca, b:b+step] * sa[:, None]
                        # Each intermediate string has at most one source per
                        # ordered pair, so the (j,q) indices are distinct.
                        tb = None if spin_sum else np.zeros_like(ta)
                        target = ta if spin_sum else tb
                        target[:, j, q] += cb[a:a+step, srcb] * sb
                        bra = cb[a:a+step, b:b+step] if not d else None
                        yield pairs, bra, ta, tb


class FCISolver(direct_spin1_symm.FCISolver):
    """Abelian real FCI using PySCF's Davidson and packed contract_2e."""

    _sector = None
    _hv_lib = None
    _max_hv_size = np.iinfo(np.int32).max
    davidson_only = True
    pspace_size = 0
    # PySCF can rerun CASCI after sorting or rotating natural orbitals.
    transform_ci_for_orbital_rotation = None

    def _space(self, norb, nelec, orbsym=None, wfnsym=None):
        nelec = tuple(_unpack_nelec(nelec, self.spin))
        if not all(0 <= n <= norb for n in nelec):
            raise ValueError("Invalid active electron numbers")
        if orbsym is None:
            orbsym = self.orbsym
        if wfnsym is None:
            wfnsym = self.wfnsym
        if orbsym is None or getattr(self.mol, 'groupname', None) in ('Dooh', 'Coov', 'SO3'):
            raise ValueError("Use an Abelian point group and provide active orbital labels")
        labels = tuple(map(int, orbsym))
        if not 1 <= norb <= 63 or len(labels) != norb or not all(0 <= i < 8 for i in labels):
            raise ValueError("Expected 1 to 63 active orbitals with Abelian symmetry labels")
        target = direct_spin1_symm._id_wfnsym(self, norb, nelec, labels, wfnsym)
        if not 0 <= target < 8:
            raise ValueError("Expected an Abelian target symmetry")
        key = (labels, nelec, int(target))
        if self._sector is None or self._sector.key != key:
            self._sector = _Sector(key)
        if self._max_hv_size is not None and self._sector.size > self._max_hv_size:
            raise OverflowError("PySCF FCIcontract_2e_symm1 uses 32-bit CI offsets")
        return self._sector

    def guess_wfnsym(self, norb, nelec, fcivec=None, orbsym=None, wfnsym=None, **kwargs):
        if orbsym is None:
            orbsym = self.orbsym
        if wfnsym is None:
            wfnsym = self.wfnsym
        # Upstream's full rectangular mask cannot index a packed restart.
        if wfnsym is None and fcivec is not None:
            if hasattr(self, "_apply_hv") and np.ndim(fcivec) == 2:
                return addons.guess_wfnsym(fcivec, norb, nelec, orbsym)
            raise ValueError("Set wfnsym when restarting from packed CI coefficients")
        return direct_spin1_symm._id_wfnsym(self, norb, nelec, orbsym, wfnsym)

    def kernel(self, h1e, eri, norb, nelec, ci0=None, tol=None, lindep=None,
               max_cycle=None, max_space=None, nroots=None, davidson_only=None,
               pspace_size=None, orbsym=None, wfnsym=None, ecore=0, **kwargs):
        if orbsym is not None:
            self.orbsym = orbsym
        self.norb = norb
        self.nelec = nelec = tuple(_unpack_nelec(nelec, self.spin))
        self.wfnsym = self.guess_wfnsym(norb, nelec, ci0, self.orbsym, wfnsym)
        space = self._space(norb, nelec)
        if nroots is None:
            nroots = self.nroots
        if not 1 <= nroots <= space.size:
            raise ValueError(f"Expected 1 to {space.size} CI roots")
        if ci0 is not None and not hasattr(self, "_apply_hv"):
            from .direct_spin1_symm import _check_ci
            guesses = ci0 if isinstance(ci0, (list, tuple)) else (ci0,)
            for c in guesses:
                _check_ci(c, space.size)
        elif (nroots == 1 and isinstance(ci0, np.ndarray)
              and (ci0.size != space.size or not ci0.flags.c_contiguous or ci0.dtype != np.float64)):
            # Do not let kernel_ms1 hold a converted copy until eig returns.
            ci0 = lambda original=ci0: [space.pack(original)]
        elif ci0 is not None:
            if isinstance(ci0, (list, tuple)):
                ci0 = [space.pack(c) for c in ci0]
            else:
                ci0 = space.pack(ci0)
        # kernel_ms1 now sees only sector-sized arrays, already in block order.
        # No full-space diagonal, symmetry mask or scatter on return.
        self.sym_allowed_idx = None
        e, c = direct_spin1.kernel_ms1(
            self, h1e, eri, norb, nelec, ci0, None, tol, lindep, max_cycle,
            max_space, nroots, True, 0, ecore=ecore, **kwargs)
        self.eci = e
        self.ci = ([x.view(direct_spin1.FCIvector) for x in c] if nroots > 1
                   else c.view(direct_spin1.FCIvector))
        return self.eci, self.ci

    def make_hdiag(self, h1e, eri, norb, nelec, compress=True):
        if h1e.shape != (norb, norb):
            raise ValueError("Invalid one-electron integral shape")
        if not (h1e.dtype == eri.dtype == np.float64):
            raise NotImplementedError("Complex Hamiltonian")
        space = self._space(norb, nelec)
        h1e = np.asarray(h1e, order='C')
        eri = ao2mo.restore(1, eri, norb)
        jdiag = np.ascontiguousarray(np.einsum('iijj->ij', eri))
        kdiag = np.ascontiguousarray(np.einsum('ijji->ij', eri))
        hdiag = np.empty(space.size)
        h, j, k = (x.ctypes.data_as(ctypes.c_void_p) for x in (h1e, jdiag, kdiag))
        for ir, block in enumerate(space.views(hdiag)):
            if block.size:
                a = space.alpha.occ[ir]
                b = space.beta.occ[ir ^ space.wfnsym]
                direct_spin1.libfci.FCImake_hdiag_uhf(
                    block.ctypes.data_as(ctypes.c_void_p), h, h, j, j, j, k, k,
                    ctypes.c_int(norb), ctypes.c_int(len(a)), ctypes.c_int(len(b)),
                    ctypes.c_int(a.shape[1]), ctypes.c_int(b.shape[1]),
                    a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p))
        return hdiag

    def get_init_guess(self, norb, nelec, nroots, hdiag, **kwargs):
        if nroots == 1:
            indices = [hdiag.argmin()]
        else:
            indices = np.argpartition(hdiag, nroots - 1)[:nroots]
        guesses = []
        for k in indices:
            x = np.zeros_like(hdiag)
            x[k] = 1.
            guesses.append(x.view(direct_spin1.FCIvector))
        return guesses

    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None,
                    orbsym=None, wfnsym=None, **kwargs):
        space = self._space(norb, nelec, orbsym, wfnsym)
        if not hasattr(self, "_apply_hv"):
            return self._contract_packed(eri, fcivec, space, link_index)
        # Preserve rectangular calls to the external BinSim adapter only.
        ci = fcivec if fcivec.shape == (space.size,) else space.pack(fcivec)
        result = self._contract_packed(eri, ci, space, link_index)
        if fcivec.size != space.size:
            result = space.unpack(result, fcivec.shape)
        return result.reshape(fcivec.shape).view(direct_spin1.FCIvector)

    def _contract_packed(self, eri, ci, space, link_index):
        links = space.hv_links if link_index is None else space.make_hv_links(link_index)
        return links.contract_2e(eri, ci, self._hv_lib)

    def make_rdm1s(self, fcivec, norb, nelec, link_index=None):
        from .packed_density import make_rdm1s
        space = self._space(norb, nelec)
        result = make_rdm1s(self, space, fcivec)
        if result is not NotImplemented:
            return result
        dm1a, dm1b = np.zeros((2, norb*norb))
        for ids, bra, ta, tb in space.intermediates(fcivec, one_body=True):
            dm1a[ids] += np.einsum('ij,ijk->k', bra, ta)
            dm1b[ids] += np.einsum('ij,ijk->k', bra, tb)
        return dm1a.reshape(norb, norb).T, dm1b.reshape(norb, norb).T

    def make_rdm1(self, fcivec, norb, nelec, link_index=None):
        a, b = self.make_rdm1s(fcivec, norb, nelec)
        return a + b

    def make_rdm12(self, fcivec, norb, nelec, link_index=None, reorder=True):
        from .density import packed_gram
        from .packed_density import make_rdm12
        space = self._space(norb, nelec)
        result = make_rdm12(self, space, fcivec, reorder)
        if result is not NotImplemented:
            return result
        dm1 = np.zeros(norb*norb)
        dm2 = np.zeros((norb*norb, norb*norb))
        for ids, bra, t, _ in space.intermediates(fcivec, spin_sum=True):
            if bra is not None:
                dm1[ids] += np.einsum('ij,ijk->k', bra, t)
            t = t.reshape(-1, ids.size)
            dm2[np.ix_(ids, ids)] += packed_gram(self, t)
        dm1 = dm1.reshape(norb, norb).T
        dm2 = dm2.reshape((norb,)*4).transpose(1, 0, 2, 3).copy()
        if reorder:
            dm1, dm2 = rdm.reorder_rdm(dm1, dm2, inplace=True)
        return dm1, dm2

    def spin_square(self, fcivec, norb, nelec):
        from .packed_density import spin_square
        space = self._space(norb, nelec)
        result = spin_square(self, space, fcivec)
        if result is not NotImplemented:
            return result
        na, nb = space.key[1]
        ss = ((na-nb)**2 / 4 + (na+nb) / 2) * np.vdot(fcivec, fcivec)
        for _, _, ta, tb in space.intermediates(fcivec):
            ss -= np.vdot(ta, tb)
        return ss, np.sqrt(1 + 4*ss)


class C1FCISolver:
    """PySCF direct_spin1 driver for an Hv that does not use link_index."""

    def kernel(self, h1e, eri, norb, nelec, ci0=None, tol=None, lindep=None,
               max_cycle=None, max_space=None, nroots=None, davidson_only=None,
               pspace_size=None, orbsym=None, wfnsym=None, ecore=0, **kwargs):
        if nroots is None:
            nroots = self.nroots
        if self.verbose >= lib.logger.WARN:
            self.check_sanity()
        self.norb = norb
        self.nelec = nelec = _unpack_nelec(nelec, self.spin)
        if nroots == 1 and isinstance(ci0, np.ndarray) and not ci0.flags.c_contiguous:
            ci0 = lambda original=ci0: [original.ravel()]
        self.eci, c = direct_spin1.kernel_ms1(
            self, h1e, eri, norb, nelec, ci0, None, tol, lindep, max_cycle,
            max_space, nroots, davidson_only, pspace_size, ecore=ecore, **kwargs)
        shape = tuple(math.comb(norb, count) for count in nelec)
        self.ci = ([x.reshape(shape).view(direct_spin1.FCIvector) for x in c] if nroots > 1
                   else c.reshape(shape).view(direct_spin1.FCIvector))
        return self.eci, self.ci

    def get_init_guess(self, norb, nelec, nroots, hdiag):
        if (nroots != 1 or hdiag.dtype != np.float64 or not hdiag.flags.c_contiguous
                or not hdiag.flags.aligned):
            return super().get_init_guess(norb, nelec, nroots, hdiag)
        a, b = _unpack_nelec(nelec, self.spin)
        rows = math.comb(norb, a)
        if not hdiag.size or hdiag.size != rows * math.comb(norb, b):
            raise ValueError("Invalid C1 Hamiltonian diagonal size")
        if a == b:
            fn = self._davidson_library.davidson_tril_argmin
            array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
            fn.argtypes = [ctypes.c_size_t, ctypes.c_int, array]
            fn.restype = ctypes.c_size_t
            threads = min(self.threads or lib.num_threads(), max(1, hdiag.size // 4096))
            index = fn(rows, threads, hdiag)
        else:
            index = hdiag.argmin()
        # Match the endpoint perturbations in direct_spin1._get_init_guess.
        x = np.zeros(hdiag.size)
        x[index] = 1.
        x[0] += 1e-5
        x[-1] -= 1e-5
        return [x.view(direct_spin1.FCIvector)]


def with_packed_ci(mc, *, spin1=direct_spin1.FCISolver, spin1_symm=FCISolver,
                   davidson_library=None):
    """Attach an Hv provider and optionally the shared parallel CASSCF routines."""
    check_casscf(mc)
    original = mc.fcisolver
    if type(original) is direct_spin1_symm.FCISolver:
        solver = spin1_symm(mc.mol)
    elif type(original) is direct_spin1.FCISolver:
        solver = spin1(mc.mol)
    else:
        raise TypeError("Attach to a direct_spin1 or direct_spin1_symm solver before wrapping it")
    solver.__dict__.update(original.__dict__)
    solver.davidson_only = True
    solver.pspace_size = 0
    if davidson_library is not None:
        from .davidson import with_parallel_davidson
        from .response import with_parallel_response
        # Only the external C1 product can skip PySCF's string link indices.
        if type(original) is direct_spin1.FCISolver and hasattr(solver, "_apply_hv"):
            lib.set_class(solver, (C1FCISolver, type(solver)))
        with_parallel_davidson(solver, davidson_library)
        with_parallel_response(mc)
    mc.fcisolver = solver
    return mc
