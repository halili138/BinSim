"""OpenMP kernels for the real, in-core parts of mcscf.mc1step."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from pyscf import lib


@lru_cache(None)
def _configure(dll):
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    for name, sizes, ints, arrays in (("orbital_gradient_pairs", 3, 2, 11),
                                      ("orbital_response", 2, 1, 10),
                                      ("orbital_keyframe", 2, 1, 4)):
        fn = getattr(dll, name)
        fn.argtypes = [ct.c_size_t] * sizes + [ct.c_int] * ints + [array] * arrays
        fn.restype = None


def _library(mc):
    dll = getattr(mc.fcisolver, "_davidson_library", None)
    if hasattr(dll, "orbital_gradient_pairs"):
        _configure(dll)
        return dll


def _real(arr, shape):
    return (isinstance(arr, np.ndarray) and arr.shape == shape and arr.dtype == np.float64
            and arr.flags.c_contiguous and arr.flags.aligned)


def _incore(eris, n, a):
    return (_real(eris.ppaa, (n, n, a, a)) and _real(eris.papa, (n, a, n, a)))


def _threads(mc, tasks, operations):
    return min(mc.fcisolver.threads or lib.num_threads(), tasks, max(1, operations // 32768))


def gradient(mc, eris, dm1, dm2, exchange, jkc, vhf, hdm):
    dll = _library(mc)
    n, a = hdm.shape[:2]
    dm1 = np.ascontiguousarray(dm1)
    if (dll is None or not _incore(eris, n, a) or not _real(dm1, (a, a))
            or not _real(dm2, (a,) * 4) or not _real(exchange, (a*a, a*a))):
        return NotImplemented
    # Allow the native streaming path to operate near the memory limit.
    # hdm is already allocated but its pages have not been touched yet.
    available = (mc.max_memory - lib.current_memory()[0]) * 1e6 - hdm.nbytes
    symmetric = getattr(eris, "_symmetric_ppaa", False)
    panel_rows = a*a + (a * (a + 1) // 2 if symmetric else a*a)
    left = available / 8 - panel_rows * a**2 - n * a**2
    threads = _threads(mc, n * ((n + 31) // 32), 2 * n**2 * a**4)
    threads = min(threads, int(left // (64 * a**2)))
    if threads < 1:
        return NotImplemented
    panels = np.empty((panel_rows, a*a))
    work = np.empty((threads, 2, 32, a*a))
    active = np.empty((n, a, a))
    dll.orbital_gradient_pairs(n, a, mc.ncore, threads, int(symmetric), eris.ppaa, eris.papa,
                               dm1, dm2, exchange, panels, work, jkc, vhf, hdm, active)
    return active.sum(axis=1)


def response(mc, eris, ua, ra, ddm, p1, p2):
    dll = _library(mc)
    n, a = ua.shape
    if (dll is None or not _incore(eris, n, a) or not _real(ddm, (n, n))
            or not _real(ua, (n, a)) or not _real(ra, (n, a))):
        return NotImplemented
    jk = np.empty((n, a, a))
    aa11 = np.empty((a,) * 4)
    a11a = np.empty_like(aa11)
    threads = _threads(mc, n, 2 * n * (n + a) * a**3)
    dll.orbital_response(n, a, threads, eris.ppaa, eris.papa, ua, ra, ddm,
                         jk, p1, p2, aa11, a11a)
    return jk.sum(axis=0), aa11, a11a


def keyframe(mc, p1, p2, dm2):
    dll = _library(mc)
    n, a = p1.shape[:2]
    if (dll is None or not _real(p1, (n, a, a*a)) or not _real(p2, (n, a*a, a))
            or not _real(dm2, (a,) * 4)):
        return NotImplemented
    out = np.empty((n, a))
    dll.orbital_keyframe(n, a, _threads(mc, n, n * a**4), p1, p2, dm2, out)
    return out


def hessian(mc, hdm, x):
    dll = getattr(mc.fcisolver, "_davidson_library", None)
    n, a = x.shape
    if (not hasattr(dll, "orbital_hessian") or not _real(hdm, (n, a, n, a))
            or x.dtype != np.float64):
        return np.einsum("purv,rv->pu", hdm, x)
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn = dll.orbital_hessian
    fn.argtypes = [ct.c_size_t, ct.c_int, array, array, array]
    fn.restype = None
    result = np.empty((n, a))
    fn(n*a, _threads(mc, n*a, (n*a)**2), hdm, np.ascontiguousarray(x), result)
    return result
