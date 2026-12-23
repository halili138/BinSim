# Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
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

"""In-core specialization of PySCF mcscf.mc_ao2mo._ERIS for real orbitals."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from pyscf import lib
from pyscf.mcscf import mc_ao2mo


@lru_cache(None)
def _configure(dll):
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    dll.orbital_ao2mo.argtypes = [ct.c_size_t] * 4 + [ct.c_int] * 2 + [array] * 9
    dll.orbital_ao2mo.restype = None


def ao2mo(mc, mo_coeff=None):
    """Return the standard ERIS object, or let PySCF handle the general case."""
    solver = mc.fcisolver
    dll = getattr(solver, "_davidson_library", None)
    mo = mc.mo_coeff if mo_coeff is None else mo_coeff
    eri = getattr(mc._scf, "_eri", None)
    if (not hasattr(dll, "orbital_ao2mo")
            or not isinstance(mo, np.ndarray) or mo.ndim != 2 or mo.dtype != np.float64
            or not isinstance(eri, np.ndarray) or eri.dtype != np.float64
            or not eri.flags.c_contiguous or not eri.flags.aligned):
        return NotImplemented
    nao, nmo = mo.shape
    nc, na = mc.ncore, mc.ncas
    no = nc + na
    pairs = nao * (nao + 1) // 2
    if (nc < 0 or na <= 0 or not no <= nmo <= nao
            or eri.size not in (pairs**2, pairs * (pairs + 1) // 2)):
        return NotImplemented

    # Match _ERIS's in-core decision. Also account for rectangular MO sets,
    # worker scratch, J/K diagonals and the two coefficient layouts.
    rows = nmo * no - no * (no - 1) // 2
    threads = min(solver.threads or lib.num_threads(), pairs,
                  max(1, pairs * nao * no * (nao + nmo) // 65536))
    if not mc.mol.incore_anyway:
        incore = mc_ao2mo._mem_usage(nc, na, nmo)[0]
        remaining = (mc.max_memory * .9 - lib.current_memory()[0]) * 1e6
        words = (rows * pairs + 2 * (nmo * na)**2 + 2 * nmo * nc
                 + 2 * nao * nmo + nmo**2)
        # Reserve space for dm_core, vj, vk and 2*vj-vk as well. They are
        # released before allocating the half transformation.
        if remaining <= incore * 1e6 + 5 * nao**2 * 8:
            return NotImplemented
        threads = min(threads, int((remaining / 8 - words) // (2 * nao**2)))
        if threads < 1:
            return NotImplemented

    _configure(dll)
    out = mc_ao2mo._ERIS.__new__(mc_ao2mo._ERIS)
    mo = np.require(mo, requirements=("C", "A"))
    mt = np.require(mo.T, requirements=("C", "A"))
    dm_core = mo[:, :nc] @ mt[:nc]
    vj, vk = mc.get_jk(mc.mol, dm_core)
    out.vhf_c = mt @ (2 * vj - vk) @ mo
    del dm_core, vj, vk

    out.j_pc = np.empty((nmo, nc))
    out.k_pc = np.empty((nmo, nc))
    out.ppaa = np.empty((nmo, nmo, na, na))
    out.papa = np.empty((nmo, na, nmo, na))
    half = np.empty((rows, pairs))
    work = np.empty((threads, 2, nao, nao))
    dll.orbital_ao2mo(nao, nmo, nc, na, threads, eri.size != pairs**2,
                      eri, mo, mt, half, work, out.j_pc, out.k_pc, out.ppaa, out.papa)
    out._symmetric_ppaa = True
    return out
