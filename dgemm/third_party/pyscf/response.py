# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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

"""Adapted from PySCF 2.12.1/2.14.0 mcscf.mc1step.CASSCF.

Keep update_casdm's orbital contractions and solve_approx_ci's subspace
algorithm, with parallel real-vector operations on the CI coefficients.
"""

import ctypes as ct
from functools import lru_cache, reduce
import math

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.mcscf import mc1step, mc1step_symm

from .davidson import _pointers, _vector
from .mc1step import ResponseEnv, kernel
from . import orbital, orbital_ao2mo, orbital_jk, orbital_ops
from .storage import check_casscf, check_scratch, require_disk


@lru_cache(None)
def _configure(dll):
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    size = [ct.c_size_t, ct.c_int]
    dll.response_residual_norms.argtypes = size + [array, array, ct.c_double, ct.c_double,
                                                   ct.c_void_p, ct.c_void_p, array]
    dll.response_residual_norms.restype = None


def _supported(mc, ci0):
    solver = mc.fcisolver
    dll = getattr(solver, "_davidson_library", None)
    return (hasattr(dll, "response_residual_norms") and 1 <= mc.ci_response_space <= 7
            and not getattr(solver, "approx_kernel", None) and getattr(solver, "nroots", 1) == 1
            and isinstance(ci0, np.ndarray) and ci0.size and ci0.ndim in (1, 2)
            and ci0.flags.c_contiguous and _vector(ci0.ravel(), ci0.size)
            and ci0.size > solver.pspace_size and callable(getattr(solver, "contract_2e", None))
            and callable(getattr(solver, "absorb_h1e", None)))


def _project(dll, threads, basis, x):
    count = len(basis)
    sums = np.zeros((threads, count + 8))
    dll.davidson_project(x.size, threads, count, _pointers(basis), x, sums)
    return sums[:, :count].sum(axis=0)


def _response_store(mc, ci, nd, ecore):
    # Current RSS already includes the input CI, AO integrals, partial
    # transforms, and any retained JK workspace. Budget the extra directions,
    # one Hv image and, for different shifts, a separate gradient.
    solver = mc.fcisolver
    mode = solver.davidson_storage
    if mode not in ("incore", "auto", "outcore"):
        raise ValueError("davidson_storage must be auto, incore or outcore")
    available = (min(mc.max_memory, solver.max_memory) - lib.current_memory()[0]) * 1e6
    extra = max(2, nd + int(ecore != 0))
    if mode != "outcore" and available >= extra * ci.nbytes:
        return None
    if mode == "incore":
        raise MemoryError(f"CI response needs up to {extra} more vectors of {ci.nbytes} bytes, "
                          f"remaining budget is {available / 1e6:.1f} MB")
    check_scratch("CI response")
    # Input CI is already resident. Retain the gradient, the current
    # direction and one image. Slice older directions within the remainder.
    spare = available - min(extra, 3) * ci.nbytes
    if spare < nd * 8:
        raise MemoryError("Insufficient memory for resident CI response vectors and disk buffers")
    disk = lib.H5TmpFile()
    disk._response_block_size = int(min(8 << 20, spare) // (nd * 8))
    return disk


def _response_blocks(xs, n, disk):
    # Keep the current direction and input CI resident for Hv. When using
    # disk, read older directions in bounded chunks for dot products and Ritz.
    step = disk._response_block_size if disk is not None else n
    for begin in range(0, n, step):
        end = min(n, begin + step)
        yield slice(begin, end), [x[begin:end] for x in xs]


def _residual(dll, threads, x, hx, energy, trial, shifted=0., gradient=None):
    partial = np.zeros((threads, 2))
    dll.response_residual_norms(x.size, threads, x, hx, energy, shifted,
                                None if trial is None else trial.ctypes.data,
                                None if gradient is None else gradient.ctypes.data, partial)
    return partial.sum(axis=0)


class ParallelResponse:
    """Specialize PySCF's small CI response subspace for a real single root."""

    gen_g_hop = orbital.gen_g_hop
    rotate_orb_cc = orbital.rotate_orb_cc

    def kernel(self, mo_coeff=None, ci0=None, callback=None, _kern=None):
        check_casscf(self, mo_coeff)
        # Use the installed frontend for symmetry labels, checkpoint setup
        # and finalization. Explicit two-step or custom drivers take priority.
        if _kern is None or _kern is mc1step.kernel:
            _kern = kernel
        try:
            return super().kernel(mo_coeff, ci0, callback, _kern)
        finally:
            self.__dict__.pop("_orbital_jk_work", None)

    def get_jk(self, mol, dm, hermi=1, with_j=True, with_k=True, omega=None):
        result = orbital_jk.get_jk(self, mol, dm, hermi, with_j, with_k, omega)
        if result is NotImplemented:
            return super().get_jk(mol, dm, hermi, with_j, with_k, omega)
        return result

    def ao2mo(self, mo_coeff=None):
        result = orbital_ao2mo.ao2mo(self, mo_coeff)
        if result is NotImplemented:
            check_scratch("AO2MO")
            return super().ao2mo(mo_coeff)
        return result

    def dump_chk(self, envs_or_file):
        # A callback can change the destination during the calculation.
        path = envs_or_file if isinstance(envs_or_file, str) else self.chkfile
        if path:
            require_disk(path, "CASSCF checkpoint")
        return super().dump_chk(envs_or_file)

    def update_casdm(self, mo, u, fcivec, e_cas, eris, envs=None):
        if envs is None:
            envs = {}
        if not _supported(self, fcivec) or np.iscomplexobj(mo) or np.iscomplexobj(u):
            return super().update_casdm(mo, u, fcivec, e_cas, eris, envs)

        nmo = mo.shape[1]
        rmat = u - np.eye(nmo)
        ncas = self.ncas
        nelecas = self.nelecas
        ncore = self.ncore
        nocc = ncore + ncas
        uc = u[:, :ncore]
        ua = u[:, ncore:nocc].copy()
        ra = rmat[:, ncore:nocc].copy()
        h1e_mo = reduce(np.dot, (mo.T, self.get_hcore(), mo))
        ddm = np.dot(uc, uc.T) * 2
        ddm[np.diag_indices(ncore)] -= 2
        if self.with_dep4:
            check_scratch("AO2MO")
            mo1 = np.dot(mo, u)
            mo1_cas = mo1[:, ncore:nocc]
            dm_core = np.dot(mo1[:, :ncore], mo1[:, :ncore].T) * 2
            vj, vk = self._scf.get_jk(self.mol, dm_core)
            h1 = (reduce(np.dot, (ua.T, h1e_mo, ua)) +
                  reduce(np.dot, (mo1_cas.T, vj - vk * .5, mo1_cas)))
            eris._paaa = self._exact_paaa(mo, u)
            h2 = eris._paaa[ncore:nocc]
            vj = vk = None
        else:
            p1aa = np.empty((nmo, ncas, ncas**2))
            paa1 = np.empty((nmo, ncas**2, ncas))
            jk = reduce(np.dot, (ua.T, eris.vhf_c, ua))
            partials = orbital_ops.response(self, eris, ua, ra, ddm, p1aa, paa1)
            if partials is NotImplemented:
                for i in range(nmo):
                    jbuf = eris.ppaa[i]
                    kbuf = eris.papa[i]
                    jk += (np.einsum('quv,q->uv', jbuf, ddm[i]) -
                           np.einsum('uqv,q->uv', kbuf, ddm[i]) * .5)
                    p1aa[i] = lib.dot(ua.T, jbuf.reshape(nmo, -1))
                    paa1[i] = lib.dot(kbuf.transpose(0, 2, 1).reshape(-1, nmo), ra)
                aa11 = lib.dot(ua.T, p1aa.reshape(nmo, -1)).reshape((ncas,) * 4)
                a11a = np.dot(ra.T, paa1.reshape(nmo, -1)).reshape((ncas,) * 4)
            else:
                delta_jk, aa11, a11a = partials
                jk += delta_jk
                del partials
            h1 = reduce(np.dot, (ua.T, h1e_mo, ua)) + jk
            aaaa = eris.ppaa[ncore:nocc, ncore:nocc, :, :]
            aa11 = aa11 + aa11.transpose(2, 3, 0, 1) - aaaa
            a11a = a11a + a11a.transpose(1, 0, 2, 3)
            a11a = a11a + a11a.transpose(0, 1, 3, 2)
            h2 = aa11 + a11a
            if isinstance(envs, ResponseEnv) and envs.keyframe is not None:
                envs.keyframe.partials = (p1aa, paa1)
            jbuf = kbuf = p1aa = paa1 = aaaa = aa11 = a11a = None

        ecore = (np.einsum('pq,pq->', h1e_mo, ddm) +
                 np.einsum('pq,pq->', eris.vhf_c, ddm))
        if not isinstance(envs, ResponseEnv):
            envs = ResponseEnv(envs)
        envs.norm_gci = None
        ci1, g = self.solve_approx_ci(h1, h2, fcivec, ecore, e_cas, envs)
        if g is not None:
            ci1 = self._check_ci_step(fcivec.ravel(), ci1, g, envs.norm_gci)
        casdm1, casdm2 = self.fcisolver.make_rdm12(ci1, ncas, nelecas)
        if envs.keyframe is not None:
            envs.keyframe.ready = True
        return casdm1, casdm2, g, ci1

    def _check_ci_step(self, x, ci1, g, norm_g=None):
        solver = self.fcisolver
        dll = solver._davidson_library
        threads = min(solver.threads or lib.num_threads(), max(1, x.size // 4096))
        parallel = _vector(ci1, x.size) and _vector(g, x.size)
        if parallel:
            ovlp = _project(dll, threads, [ci1], x)[0]
            if norm_g is None:
                norm_g = math.sqrt(_project(dll, threads, [g], g)[0])
        else:
            ovlp = np.dot(x, ci1.ravel())
            if norm_g is None:
                norm_g = np.linalg.norm(g)
        if 1 - abs(ovlp) > norm_g * self.ci_grad_trust_region:
            logger.debug(self, '<ci1|ci0>=%5.3g |g|=%5.3g, ci1 out of trust region', ovlp, norm_g)
            if parallel:
                # The residual kernel computes g - (-1) * x and its norm in one pass.
                _configure(dll)
                if (not ci1.flags.owndata or not ci1.flags.writeable
                        or np.shares_memory(ci1, x) or np.shares_memory(ci1, g)):
                    ci1 = np.empty(x.size)
                else:
                    ci1 = np.asarray(ci1)
                norm2, _ = _residual(dll, threads, x, g, -1., ci1)
                dll.davidson_scale(x.size, threads, ci1, 1 / np.sqrt(norm2), ci1)
            else:
                ci1 = x + g
                ci1 *= 1 / np.linalg.norm(ci1)
        return ci1

    def solve_approx_ci(self, h1, h2, ci0, ecore, e_cas, envs):
        solver = self.fcisolver
        if not _supported(self, ci0) or np.iscomplexobj(h1) or np.iscomplexobj(h2):
            return super().solve_approx_ci(h1, h2, ci0, ecore, e_cas, envs)

        dll = solver._davidson_library
        _configure(dll)
        n = ci0.size
        threads = min(solver.threads or lib.num_threads(), max(1, n // 4096))
        h2eff = solver.absorb_h1e(h1, h2, self.ncas, self.nelecas, .5)
        nd = min(self.ci_response_space, n)
        disk = _response_store(self, ci0, nd, ecore)
        try:
            return self._response_basis(h2eff, ci0, ecore, e_cas, envs, nd, threads, disk)
        finally:
            if disk is not None:
                disk.close()

    def _response_basis(self, h2eff, ci0, ecore, e_cas, envs, nd, threads, disk):
        solver = self.fcisolver
        dll = solver._davidson_library
        n = ci0.size
        heff = np.empty((nd, nd))
        seff = np.empty((nd, nd))
        xs = [ci0.ravel()]
        norm2 = 1.
        for i in range(nd):
            x = xs[i]
            hx = solver.contract_2e(h2eff, ci0 if i == 0 else x, self.ncas, self.nelecas).ravel()
            if not _vector(hx, n):
                raise ValueError("CI response Hv must return a contiguous real float64 vector")
            if i == 0:
                g = np.empty_like(hx)

            # H is real symmetric. Project the current Hx onto earlier x
            # vectors instead of keeping an entire second basis of images.
            heff[i, :i + 1] = 0.
            seff[i, :i] = 0.
            for sl, block in _response_blocks(xs, n, disk):
                heff[i, :i + 1] += _project(dll, threads, block, hx[sl])
                if i:
                    seff[i, :i] += _project(dll, threads, block[:-1], x[sl])
                del block
            heff[:i, i] = heff[i, :i]
            seff[:i, i] = seff[i, :i]
            seff[i, i] = norm2

            if i and i + 1 == nd:
                del hx
                break
            # PySCF shifts the CI gradient by e_cas - ecore and expands
            # the response space with (H - e_cas) x, even on step zero.
            # The basis is read-only. If both shifts agree, store the
            # gradient once and use it as the first Krylov direction.
            if i == 0 and ecore == 0 and nd > 1:
                trial = g
                norm2, _ = _residual(dll, threads, x, hx, e_cas, trial)
                grad2 = norm2
            else:
                if disk is not None and i > 0 and x is not g:
                    # Every noninitial direction is ours. Spill it after
                    # projection and reuse its storage for the next residual.
                    xs[i] = disk.create_dataset(str(i), data=x)
                    trial = x
                else:
                    trial = np.empty_like(hx) if i + 1 < nd else None
                norm2, grad2 = _residual(dll, threads, x, hx, e_cas, trial,
                                         e_cas - ecore, g if i == 0 else None)
            if i == 0 and isinstance(envs, ResponseEnv):
                envs.norm_gci = math.sqrt(grad2)
            del hx
            if trial is None or math.sqrt(norm2) < solver.conv_tol ** .5:
                del trial
                break
            xs.append(trial)
            del x, trial

        m = len(xs)
        _, coeff, _ = lib.safe_eigh(heff[:m, :m], seff[:m, :m])
        ci1 = np.empty_like(xs[0])
        coeff = np.ascontiguousarray(coeff[:, 0])
        for sl, block in _response_blocks(xs, n, disk):
            dll.response_combine(sl.stop - sl.start, threads, m, _pointers(block), coeff, ci1[sl])
            del block
        return ci1, g


def with_parallel_response(mc):
    """Attach only to CASSCF instances using the standard PySCF response."""
    frontend = getattr(getattr(mc, "kernel", None), "__func__", None)
    if (frontend in (mc1step.CASSCF.kernel, mc1step_symm.SymAdaptedCASSCF.kernel)
            and all(getattr(getattr(mc, name, None), "__func__", None) is getattr(mc1step.CASSCF, name)
                    for name in ("solve_approx_ci", "update_casdm", "gen_g_hop", "rotate_orb_cc",
                                 "ao2mo", "get_jk"))):
        lib.set_class(mc, (ParallelResponse, type(mc)))
    return mc
