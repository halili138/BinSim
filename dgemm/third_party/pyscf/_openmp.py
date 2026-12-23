"""Load a local OpenMP library alongside a PySCF wheel."""

import ctypes as ct
import os

from pyscf import lib


def open_library(path):
    # PySCF wheels can load a private OpenMP runtime which has already
    # bound this thread to place 0. Give a second runtime the same places
    # during initialization. Preserve any application-specific affinity.
    omp = lib.numpy_helper._np_helper
    if not hasattr(omp, "omp_get_num_places") or omp.omp_get_num_places() < 2:
        return ct.CDLL(path)

    def cpus(place):
        ids = (ct.c_int * omp.omp_get_place_num_procs(place))()
        omp.omp_get_place_proc_ids(place, ids)
        return set(ids)

    current = os.sched_getaffinity(0)
    if omp.omp_get_place_num() != 0 or current != cpus(0):
        return ct.CDLL(path)
    places = set().union(*(cpus(i) for i in range(omp.omp_get_num_places())))
    try:
        os.sched_setaffinity(0, places)
        return ct.CDLL(path)
    finally:
        os.sched_setaffinity(0, current)
