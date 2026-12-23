"""Real direct_spin1 density matrices from electron or hole pair amplitudes."""

import ctypes as ct
import math

import numpy as np
from pyscf import lib
from pyscf.fci.addons import _unpack_nelec
from pyscf.fci import cistring


def packed_gram(solver, tile):
    """Contract a symmetry-allowed E_pq|CI> tile without unpacking the CI."""
    fn = getattr(getattr(solver, "_davidson_library", None), "pyscf_packed_gram", None)
    if fn is None:
        return tile.T @ tile
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [array, ct.c_int, ct.c_int, ct.c_int, array]
    fn.restype = None
    rows, width = tile.shape
    ld = (width + 7) & ~7
    if width != ld:
        tile = np.pad(tile, ((0, 0), (0, ld - width)))
    out = np.empty((ld, ld))
    threads = min(solver.threads or lib.num_threads(), ld // 8, max(1, rows * ld * ld // 262144))
    fn(tile, ld, rows, threads, out)
    return out[:width, :width]


def _inverse_links(n, electrons, holes, *, singles_only=False):
    # Start at an intermediate determinant and recover the source in the CI.
    step = 1 if holes else -1
    link = cistring.gen_des_str_index if holes else cistring.gen_cre_str_index
    count = n - electrons if holes else electrons
    if not count:
        return None, None
    first = link(range(n), electrons + step)
    single = np.ascontiguousarray(first[:, :, [int(holes), 2, 3]])
    if singles_only or count == 1:
        return single, None

    # Each link table is ordered by orbital. After taking orbital i, the
    # remaining orbital j > i moves to position j-1 on the next link.
    second = link(range(n), electrons + 2 * step)
    i, j = np.triu_indices(second.shape[1], 1)
    p = second[:, i, int(holes)]
    r, src, phase = single[second[:, i, 2], j - 1].transpose(2, 0, 1)
    pair = np.empty((*p.shape, 3), dtype=np.int32)
    pair[:, :, 0] = r * (r - 1) // 2 + p
    pair[:, :, 1] = src
    pair[:, :, 2] = phase * second[:, i, 3]
    return single, pair


def _maps(n, a, b, holes):
    sa, aa = _inverse_links(n, a, holes)
    sb, bb = (sa, aa) if a == b else _inverse_links(n, b, holes)
    beta = None
    if sa is not None and sb is not None:
        beta = np.zeros((len(sb), n), dtype=np.int32)
        beta[np.arange(len(sb))[:, None], sb[:, :, 0]] = (sb[:, :, 1] + 1) * sb[:, :, 2]
    return aa, bb, sa, beta


def _workspace_stride(pairs, ld):
    # Match pyscf_pair_gram_tri. Padded private triangle, 8-row Gram
    # bands through the diagonal block and one 96-row input panel.
    triangle = (pairs * (pairs + 1) // 2 + 7) & ~7
    return triangle + ld * (ld + 8) // 2 + 96 * ld


def _gram(fn, ci, solver, links, pairs, transpose=False, beta=None):
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [array, ct.c_int, ct.c_int, index, ct.c_int, ct.c_int, ct.c_int,
                   ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, array, array]
    fn.restype = None
    count, active, _ = links.shape
    if beta is None:
        rows, orbitals = ci.shape[0 if transpose else 1], 1
    else:
        rows, orbitals = beta.shape
    ld = (active * orbitals + 7) & ~7
    # For dilute active spaces a private pair matrix can exceed the CI
    # vector itself. Budget one output and at least one worker's scratch.
    stride = _workspace_stride(pairs, ld)
    available = (solver.max_memory - lib.current_memory()[0]) * 1e6
    threads = min(solver.threads or lib.num_threads(), count, max(1, ci.size // 4096))
    if 8 * (pairs * pairs + threads * stride) > available:
        threads = max(1, int((available / 8 - pairs * pairs) // stride))
    work = np.empty((threads, stride))
    gram = np.empty((pairs, pairs))
    fn(ci, ci.shape[1], transpose, links, count, active, rows,
       None if beta is None else beta.ctypes.data, orbitals, pairs, threads, work, gram)
    return gram


def _electron_density(dm1, dm2, holes):
    # Anticommuting the hole operators through the two creation operators
    # gives the direct and exchange delta terms. Retain the CI norm for
    # unnormalized input. All matrices here are real and Hermitian.
    n = len(dm1)
    norm2 = dm1.trace() / holes
    eye = np.eye(n)
    diag = np.arange(n)
    dm2[diag, diag, :, :] += 4 * norm2 * eye - 2 * dm1
    dm2[:, :, diag, diag] -= 2 * dm1[:, :, None]
    dm2[:, diag, diag, :] += dm1[:, None, :] - 2 * norm2 * eye[:, None, :]
    dm2[diag, :, :, diag] += dm1.T
    return 2 * norm2 * eye - dm1, dm2


def _density_input(solver, fcivec, norb, nelec, order):
    # The previous rectangular layout requires a larger work buffer.
    fn = getattr(solver._davidson_library, "pyscf_pair_gram_tri", None)
    if (fn is None or not isinstance(fcivec, np.ndarray) or fcivec.dtype != np.float64
            or not fcivec.flags.c_contiguous or not fcivec.flags.aligned or not 1 <= norb < 64):
        return NotImplemented
    n = int(norb)
    a, b = map(int, _unpack_nelec(nelec, solver.spin))
    holes = a + b > n
    count = 2 * n - a - b if holes else a + b
    if count < order or not (0 <= a <= n and 0 <= b <= n):
        return NotImplemented
    na, nb = math.comb(n, a), math.comb(n, b)
    if fcivec.size != na * nb or max(na, nb) > np.iinfo(np.int32).max:
        return NotImplemented
    # PySCF addresses the intermediate strings with int32.
    for electrons in (a, b):
        for delta in range(1, order + 1):
            k = electrons + delta if holes else electrons - delta
            if 0 <= k <= n and math.comb(n, k) > np.iinfo(np.int32).max:
                return NotImplemented
    return fn, (n, a, b, holes), np.asarray(fcivec).reshape(na, nb), count


def make_rdm1(solver, fcivec, norb, nelec):
    """Contract single removal or addition amplitudes for canonicalization."""
    data = _density_input(solver, fcivec, norb, nelec, 1)
    if data is NotImplemented:
        return NotImplemented
    fn, key, ci, count = data
    n, a, b, holes = key
    if getattr(solver, "_rdm1_maps", (None,))[0] != key:
        if getattr(solver, "_density_maps", (None,))[0] == key:
            sa = solver._density_maps[3]
        else:
            sa, _ = _inverse_links(n, a, holes, singles_only=True)
        sb = sa if a == b else _inverse_links(n, b, holes, singles_only=True)[0]
        solver._rdm1_maps = key, sa, sb
    _, sa, sb = solver._rdm1_maps
    dm1 = np.zeros((n, n))
    if sa is not None:
        dm1 += _gram(fn, ci, solver, sa, n)
    if sb is not None:
        dm1 += _gram(fn, ci, solver, sb, n, transpose=True)
    if holes:
        dm1 = 2 * (dm1.trace() / count) * np.eye(n) - dm1
    return dm1.T


def make_rdm12(solver, fcivec, norb, nelec, reorder):
    """Use triangular pair Gram matrices for a C1 real, rectangular CI."""
    data = _density_input(solver, fcivec, norb, nelec, 2)
    if data is NotImplemented:
        return NotImplemented
    fn, key, ci, count = data
    n, a, b, holes = key
    if getattr(solver, "_density_maps", (None,))[0] != key:
        solver._density_maps = (key, *_maps(*key))
        if getattr(solver, "_rdm1_maps", (None,))[0] == key:
            single = solver._density_maps[3]
            solver._rdm1_maps = key, single, single if a == b else solver._rdm1_maps[2]
    _, aa, bb, single, beta = solver._density_maps
    # Index pair amplitudes by (p,r), (q,s). Apply antisymmetry to
    # recover both orders of each same-spin pair.
    p, r = np.tril_indices(n, -1)
    same = np.zeros((len(p), len(p)))
    if aa is not None:
        same += _gram(fn, ci, solver, aa, len(p))
    if bb is not None:
        same += _gram(fn, ci, solver, bb, len(p), transpose=True)
    pair = np.zeros((n, n, n, n))
    pair[p[:, None], r[:, None], p, r] = same
    pair[p[:, None], r[:, None], r, p] = -same
    pair[r, p] = -pair[p, r]
    del same
    if beta is not None:
        mixed = _gram(fn, ci, solver, single, n * n, beta=beta).reshape(pair.shape)
        pair += mixed
        pair += mixed.transpose(1, 0, 3, 2)
        del mixed
    dm2 = pair.transpose(0, 2, 1, 3).copy()
    dm1 = np.einsum("pqrr->pq", dm2) / (count - 1)
    if holes:
        dm1, dm2 = _electron_density(dm1, dm2, count)
    if not reorder:
        diag = np.arange(n)
        dm2[:, diag, diag, :] += dm1.T[:, None, :]
    return dm1.T, dm2
