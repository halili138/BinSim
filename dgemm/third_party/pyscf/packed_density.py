"""OpenMP transition densities and spin-flip norms for real Abelian CI sectors."""

import ctypes as ct
import math

import numpy as np
from pyscf import lib
from pyscf.fci import cistring, direct_spin1_symm, rdm


_real = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_offset = np.ctypeslib.ndpointer(dtype=np.uintp, flags=("C_CONTIGUOUS", "ALIGNED"))


class _Block(ct.Structure):
    _fields_ = [(key, ct.c_size_t) for key in ("end_tile", "size", "cols", "stride", "a0", "b0")]
    _fields_ += [(key, ct.c_void_p) for key in ("ap", "al", "bp", "bl")]


class _SpinBlock(ct.Structure):
    _fields_ = [("rows", ct.c_size_t), ("blocks", ct.c_size_t),
                ("alpha", ct.c_void_p), ("beta", ct.c_void_p)]


def _function(solver, space, ci, name):
    if (isinstance(ci, np.ndarray) and ci.size == space.size and ci.dtype == np.float64
            and ci.flags.c_contiguous and ci.flags.aligned):
        return getattr(getattr(solver, "_davidson_library", None), name, None)


def _blocks(space, d):
    # Pack only metadata. CSR arrays stay alive on the sector and the
    # actual CI never leaves the original concatenated irrep blocks.
    alpha, beta = space.packed_density_links
    offsets = [0]
    for a, b in space.blocks:
        offsets.append(offsets[-1] + a.size * b.size)
    blocks = []
    tiles = 0
    for g, (a, b) in enumerate(space.blocks):
        other, cols = space.blocks[g ^ d]
        size = a.size * cols.size
        if not size or not (other.size or b.size):
            continue
        ap, al = alpha[g, d]
        bp, bl = beta[g ^ d ^ space.wfnsym, d]
        tiles += (size + 95) // 96
        blocks.append(_Block(tiles, size, cols.size, b.size, offsets[g ^ d], offsets[g],
                             ap.ctypes.data, al.ctypes.data, bp.ctypes.data, bl.ctypes.data))
    return (_Block * len(blocks))(*blocks), tiles


def _contract(solver, space, ci, fn, out, one_body):
    fn.argtypes = [_real, ct.POINTER(_Block), ct.c_size_t, ct.c_int, ct.c_int,
                   ct.c_void_p, ct.c_int, _real, _real]
    fn.restype = None
    groups = space.pairs[:1] if one_body else space.pairs
    # A single work allocation is reused for all shifts. d=0 has the
    # largest pair count by Cauchy-Schwarz applied to orbital populations.
    width = groups[0].size
    ld = (width + 7) & ~7
    stride = 2 * ld if one_body else ld * (ld + 8) // 2 + 96 * ld
    blocks, tiles = _blocks(space, 0)
    available = (solver.max_memory - lib.current_memory()[0]) * 1e6
    threads = min(solver.threads or lib.num_threads(), max(1, ci.size // (2048 if one_body else 256)))
    if threads * stride * 8 > available:
        threads = max(1, int(available // (stride * 8)))
    work = np.empty((threads, stride))
    for d, pairs in enumerate(groups):
        if not pairs.size:
            continue
        if d:
            blocks, tiles = _blocks(space, d)
        if not tiles:
            continue
        ids = None if one_body else np.ascontiguousarray(pairs, dtype=np.int32)
        fn(ci, blocks, tiles, min(threads, tiles), pairs.size,
           None if ids is None else ids.ctypes.data, space.norb, work, out)


def make_rdm1s(solver, space, ci):
    fn = _function(solver, space, ci, "pyscf_packed_density")
    if fn is None:
        return NotImplemented
    n, ids = space.norb, space.pairs[0]
    parts = np.empty((2, (ids.size + 7) & ~7))
    _contract(solver, space, ci, fn, parts, True)
    dm = np.zeros((2, n * n))
    dm[:, ids] = parts[:, :ids.size]
    a, b = dm.reshape(2, n, n)
    return a.T, b.T


def make_rdm12(solver, space, ci, reorder=True):
    fn = _function(solver, space, ci, "pyscf_packed_density")
    if fn is None:
        return NotImplemented
    dm2 = np.zeros((space.norb,) * 4)
    _contract(solver, space, ci, fn, dm2, False)
    # Before normal ordering, sum_r E_rr is the number operator. This
    # recovers the spin trace without a second pass over the CI.
    dm1 = np.einsum("pqrr->qp", dm2) / max(1, sum(space.key[1]))
    if reorder:
        return rdm.reorder_rdm(dm1, dm2, inplace=True)
    return dm1, dm2


def spin_links(space):
    """Map outward S+ or S- targets to packed source rows and beta packets."""
    n, (na, nb) = space.norb, space.key[1]
    if max(na, nb) == n or not min(na, nb):
        return np.empty(0, dtype=np.uintp), 0, []
    up = na > nb or (na == nb and 2 * nb <= n)
    a, b = (na + 1, nb - 1) if up else (na - 1, nb + 1)
    # PySCF uses int32 offsets into [target, link, 4] tables.
    for electrons, count in ((a, a if up else n - a), (b, n - b if up else b)):
        if 4 * math.comb(n, electrons) * count > np.iinfo(np.int32).max:
            return NotImplemented
    create, destroy = cistring.gen_cre_str_index, cistring.gen_des_str_index
    alpha = (destroy if up else create)(range(n), a)
    beta = (create if up else destroy)(range(n), b)
    ia, ib = (direct_spin1_symm.argsort_strs_by_irrep(
        cistring.make_strings(range(n), k), space.orbsym) for k in (a, b))
    offsets = np.empty(len(space.alpha.strings), dtype=np.uintp)
    rank = np.empty(len(space.beta.strings), dtype=np.int32)
    start = 0
    for rows, cols in space.blocks:
        offsets[rows] = start + np.arange(rows.size, dtype=np.uintp) * cols.size
        rank[cols] = np.arange(cols.size, dtype=np.int32)
        start += rows.size * cols.size

    sectors = []
    for g, rows in enumerate(ia):
        cols = ib[g ^ space.wfnsym]
        if not rows.size or not cols.size:
            continue
        # For a fixed flipped orbital, all valid beta sources belong to
        # the same irrep. Their addresses are local to that source row.
        blocks = (cols.size + 7) // 8
        links = beta[cols]
        idx = np.arange(cols.size)[:, None]
        orbital = links[:, :, 0 if up else 1]
        packets = np.zeros((n, blocks, 10), dtype=np.int32)
        packets[orbital, idx // 8, idx % 8 + 2] = rank[links[:, :, 2]]
        signs = np.zeros((n, blocks, 8), dtype=np.int8)
        signs[orbital, idx // 8, idx % 8] = links[:, :, 3]
        packets[:, :, 0] = np.packbits(signs != 0, axis=2, bitorder="little")[:, :, 0]
        packets[:, :, 1] = np.packbits(signs < 0, axis=2, bitorder="little")[:, :, 0]
        sectors.append((alpha[rows], packets))
    return offsets, alpha.shape[1], sectors


def spin_square(solver, space, ci):
    fn = _function(solver, space, ci, "pyscf_packed_spin_square")
    if fn is None or space.packed_spin_links is NotImplemented:
        return NotImplemented
    offsets, nlinks, sectors = space.packed_spin_links
    blocks = (_SpinBlock * len(sectors))(*(
        _SpinBlock(len(a), b.shape[1], a.ctypes.data, b.ctypes.data) for a, b in sectors))
    fn.argtypes = [ct.c_size_t, _offset, ct.c_int, ct.c_double, _real, ct.c_int,
                   ct.c_int, ct.POINTER(_SpinBlock)]
    fn.restype = ct.c_double
    threads = min(solver.threads or lib.num_threads(), max(1, ci.size // 2048))
    na, nb = space.key[1]
    m = abs(na - nb) * .5
    ss = fn(ci.size, offsets, threads, m * (m + 1), ci, nlinks, len(blocks), blocks)
    return ss, math.sqrt(1 + 4 * ss)
