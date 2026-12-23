"""In-core RHF JK for the real AO densities used by PySCF CASSCF."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from pyscf import lib
from pyscf.scf import hf


@lru_cache(None)
def _configure(dll):
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    dll.orbital_jk.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int] + [array] * 5
    dll.orbital_jk.restype = None


def get_jk(mc, mol, dm, hermi=1, with_j=True, with_k=True, omega=None):
    """Use an existing s8 array only when PySCF would call RHF's in-core JK."""
    mf, solver = mc._scf, mc.fcisolver
    dll = getattr(solver, "_davidson_library", None)
    eri = getattr(mf, "_eri", None)
    if (hermi != 1 or not with_j or not with_k or omega is not None
            or not isinstance(mf, hf.RHF)
            or (mol is not None and mol is not mf.mol)
            or getattr(mf.get_jk, "__func__", None) is not hf.RHF.get_jk
            or not hasattr(dll, "orbital_jk")
            or not isinstance(eri, np.ndarray) or eri.ndim != 1 or eri.dtype != np.float64
            or not eri.flags.c_contiguous or not eri.flags.aligned):
        return NotImplemented
    dms = np.asarray(dm)
    if (dms.dtype != np.float64 or dms.ndim not in (2, 3)
            or dms.shape[-1] == 0 or dms.shape[-2] != dms.shape[-1]):
        return NotImplemented
    n = dms.shape[-1]
    count = dms.size // (n * n)
    pairs = n * (n + 1) // 2
    if count not in (1, 2) or eri.size != pairs * (pairs + 1) // 2:
        return NotImplemented

    dms = np.require(dms, requirements=("C", "A"))
    stride = count * (pairs + n * n)
    threads = min(solver.threads or lib.num_threads(), max(1, eri.size // 131072))
    # The ERI is already resident. Keep at least one worker instead of falling
    # back to PySCF's full team of private, uncompressed output matrices.
    # Hold the reusable buffers only while the AH generator is live.
    work = mc.__dict__.get("_orbital_jk_work")
    if work is not None and work.shape[1] != stride:
        work = mc._orbital_jk_work = None
    remaining = (mc.max_memory - lib.current_memory()[0]) * 1e6
    if work is not None:
        remaining += work.nbytes
    if remaining < (threads * stride + 2 * dms.size) * 8:
        threads = max(1, int((remaining / 8 - 2 * dms.size) // stride))

    _configure(dll)
    if work is None or work.shape != (threads, stride):
        if work is not None:
            work = mc._orbital_jk_work = None
        work = np.empty((threads, stride))
        if "_orbital_jk_work" in mc.__dict__:
            mc._orbital_jk_work = work
    vj, vk = np.empty_like(dms), np.empty_like(dms)
    dll.orbital_jk(n, count, threads, eri, dms, work, vj, vk)
    return vj, vk
