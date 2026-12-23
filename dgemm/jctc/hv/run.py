#!/usr/bin/env python3
"""Compare one complete BinSim and PySCF Hv, or time one local PySCF kernel."""

import argparse
import ctypes
from importlib import import_module
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import struct
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter, process_time

# A PySCF wheel may bind the launching thread as soon as its OpenMP runtime loads.
allowed_cpus = os.sched_getaffinity(0)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "close")
os.environ.setdefault("OMP_PLACES", "cores")
os.environ.update(OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1")

import numpy as np
import pyscf
from pyscf.fci import cistring, direct_spin1

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from third_party.pyscf import paper_spin1_symm


def read_integrals(path):
    """Read real BSI1 v1 integrals, undoing the h2[p,r,s,q] storage permutation."""
    with path.open("rb") as stream:
        magic, version, n, na, nb, nirrep, order, offset = struct.unpack("<IiiiiQid", stream.read(40))
        if magic != 0x31495342 or version != 1 or order != 0:
            raise ValueError("Expected real BSI1 v1 integrals in aabb order")
        if not (0 < na == nb <= n < 64 and nirrep in (1, 2, 4, 8)):
            raise ValueError("Expected equal nonzero spin counts and an Abelian point group")

        def array(dtype, size):
            count, = struct.unpack("<Q", stream.read(8))
            if count != size:
                raise ValueError("Unexpected integral array length")
            data = np.fromfile(stream, dtype=dtype, count=count)
            if data.size != count or not np.isfinite(data).all():
                raise ValueError("Truncated or nonfinite integrals")
            return data

        alpha, beta = array("<u8", n), array("<u8", n)
        if not np.array_equal(alpha, beta) or np.any(alpha >= nirrep):
            raise ValueError("Expected matching alpha and beta orbital labels")
        h1 = array("<f8", n**2).reshape((n, n), order="F")
        h2 = array("<f8", n**4).reshape((n,) * 4, order="F")
        if stream.read(1) or not math.isfinite(offset):
            raise ValueError("Invalid BSI1 file")
    return n, (na, nb), offset, alpha.astype(np.int32), h1, h2.transpose(0, 3, 1, 2)


def initialize(args, strings, buckets, labels, dimension):
    """Check all occupation masks before allocating the shared CI vectors."""
    with TemporaryFile() as order, TemporaryFile() as x, TemporaryFile() as y:
        labels.astype("<u8").tofile(order)
        for irrep, indices in enumerate(buckets):
            if indices.size:
                np.asarray([irrep], dtype="<u8").tofile(order)
                strings[indices].astype("<u8").tofile(order)
        order.seek(0)
        compare = args.mode == "compare"
        fds = (x.fileno(), y.fileno()) if compare else (x.fileno(),)
        command = [args.build_dir / "binsim_jctc_product", args.case / "operator.ham", *map(str, fds)]
        previous = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, allowed_cpus)
            result = subprocess.check_output(command, stdin=order, pass_fds=fds)
        finally:
            os.sched_setaffinity(0, previous)
        if int(result) != dimension:
            raise ValueError("BinSim and PySCF dimensions differ")

        def view(file, mode):
            return np.asarray(np.memmap(file, mode=mode, dtype="<f8", shape=(dimension,)))

        if compare:
            return view(x, "r"), view(y, "r")
        return view(x, "r+"), None


def check_vector(v, dimension):
    if v.shape != (dimension,) or v.dtype != np.float64:
        raise ValueError("Unexpected CI vector layout")
    norm = float(np.linalg.norm(np.asarray(v)))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Zero or nonfinite CI vector norm")
    return norm


def compare(apply, x, binsim):
    norm = check_vector(x, x.size)
    if abs(norm - 1.0) > 1e-10:
        raise ValueError("The shared input is not normalized")
    reference = apply(x)
    rnorm = check_vector(reference, x.size)
    bnorm = check_vector(binsim, x.size)
    # Measure the absolute difference between raw products, with bounded scratch space.
    squares = []
    for start in range(0, x.size, 1 << 20):
        block = slice(start, start + (1 << 20))
        diff = binsim[block] - reference[block]
        squares.append(float(np.dot(diff, diff)))
    return dict(initial_norm=norm, binsim_norm_Ha=bnorm, pyscf_norm_Ha=rnorm,
                difference_norm_Ha=math.sqrt(math.fsum(squares)))


def measure(apply, x):
    raw_norm = check_vector(x, x.size)
    x *= 1.0 / raw_norm
    samples = []
    for step in range(4):
        cpu = process_time()
        start = perf_counter()
        y = apply(x)
        elapsed = perf_counter() - start
        cpu_elapsed = process_time() - cpu
        norm = check_vector(y, x.size)
        samples.append(dict(step=step, warmup=step == 0, wall_s=elapsed, cpu_s=cpu_elapsed, hpsi_norm=norm))
        y *= 1.0 / norm
        x = y
    return dict(raw_input_norm=raw_norm, samples=samples, mean_s=statistics.mean(s["wall_s"] for s in samples[1:]),
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run(args):
    variant = "pyscf" if args.mode == "compare" else args.mode
    libfci = import_module(f"third_party.{variant}._library").libfci
    expected = root / "third_party" / variant / "build" / f"lib{variant}_fci.so"
    if not expected.samefile(libfci._name):
        raise RuntimeError(f"Unexpected FCI library {libfci._name}")
    threads = int(os.environ["OMP_NUM_THREADS"])
    if not 1 <= threads <= 256:
        raise ValueError("Local PySCF contracts require 1 to 256 OpenMP threads")
    pyscf.lib.num_threads(threads)
    libfci.openblas_set_num_threads.argtypes = [ctypes.c_int]
    libfci.openblas_set_num_threads.restype = None
    libfci.openblas_set_num_threads(1)
    if libfci.omp_get_max_threads() != threads or libfci.openblas_get_num_threads() != 1:
        raise RuntimeError("Check the OpenMP and OpenBLAS thread counts")
    libfci.openblas_get_config.restype = ctypes.c_char_p

    n, nelec, offset, labels, h1, eri = read_integrals(args.case / "integrals.bin")
    count = math.comb(n, nelec[0])
    if 4 * count * nelec[0] * (n - nelec[0] + 1) > 2**31 - 1:
        raise OverflowError("JCTC reference exceeds PySCF's 32-bit link offsets")
    strings = cistring.make_strings(range(n), nelec[0])
    buckets = paper_spin1_symm.argsort_strs_by_irrep(strings, labels)
    dimension = sum(idx.size**2 for idx in buckets)
    if dimension > 2**31 - 1:
        raise OverflowError("JCTC reference exceeds PySCF's 32-bit CI offsets")
    links = cistring.gen_linkstr_index_trilidx(range(n), nelec[0])
    effective = direct_spin1.absorb_h1e(h1 + np.eye(n) * (offset / sum(nelec)), eri, n, nelec, 0.5)

    def apply(v):
        return paper_spin1_symm.contract_2e(effective, v, n, nelec, link_index=(links, links),
                                            orbsym=labels, wfnsym=0, libfci=libfci)

    record = dict(system=args.case.resolve().name, mode=args.mode, norb=n, nelec=nelec, seed=2026,
                  dimension=dimension, sector=0, scalar_offset_Ha=offset, orbital_labels=labels.tolist(),
                  ordered_spin_strings_checked=strings.size, blocks=sum(bool(idx.size) for idx in buckets),
                  openmp_threads=threads, openblas_threads=1, openblas_config=libfci.openblas_get_config().decode(),
                  source=libfci._name, pyscf=pyscf.__version__, numpy=np.__version__, python=platform.python_version(),
                  node=platform.node(), allowed_cpus=sorted(allowed_cpus), omp_places=os.environ["OMP_PLACES"],
                  omp_proc_bind=os.environ["OMP_PROC_BIND"])
    # Do not retain the initial mapping after the first timed multiplication.
    if args.mode == "compare":
        record.update(compare(apply, *initialize(args, strings, buckets, labels, dimension)))
    else:
        record.update(measure(apply, initialize(args, strings, buckets, labels, dimension)[0]))
    masks = []
    for task in Path("/proc/self/task").iterdir():
        try:
            masks.append(sorted(os.sched_getaffinity(int(task.name))))
        except ProcessLookupError:
            continue
    record["thread_masks"] = sorted(masks)
    print(json.dumps(record, indent=2, allow_nan=False))
    if args.mode == "compare" and record["difference_norm_Ha"] >= 1e-12:
        raise SystemExit("Difference norm reaches or exceeds 1e-12 Ha")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "pyscf", "pyscf_opt"))
    parser.add_argument("case", type=Path, help="Directory containing integrals.bin and operator.ham")
    parser.add_argument("--build-dir", type=Path, default=root / "build")
    run(parser.parse_args())
