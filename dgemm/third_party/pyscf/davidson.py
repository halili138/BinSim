#!/usr/bin/env python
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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

"""In-core, real single-root specialization of PySCF 2.12.1 lib.linalg_helper.davidson1."""

from collections.abc import Mapping
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.fci import direct_spin1_symm
from pyscf.lib import linalg_helper, logger
from pyscf.lib.exceptions import LinearDependencyError

from ._openmp import open_library
from .storage import check_scratch


_DEFAULT_LIBRARY = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@lru_cache(None)
def _load(path):
    dll = open_library(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    basis = ct.POINTER(ct.c_void_p)
    size = [ct.c_size_t, ct.c_int]
    subspace = size + [ct.c_int, basis]
    dll.davidson_scale.argtypes = size + [array, ct.c_double, array]
    dll.davidson_project.argtypes = subspace + [array, array]
    dll.davidson_restart.argtypes = subspace + [basis, array, ct.c_double, array, array, array]
    dll.davidson_ritz.argtypes = subspace + [basis, array, ct.c_double, array, ct.c_double,
                                             ct.c_void_p, array, array]
    dll.response_combine.argtypes = subspace + [array, array]
    dll.davidson_orth.argtypes = subspace + [array, array, array]
    for fn in (dll.davidson_scale, dll.davidson_project, dll.davidson_restart,
               dll.davidson_ritz, dll.davidson_orth, dll.response_combine):
        fn.restype = None
    return dll


def _vector(x, size):
    return (isinstance(x, np.ndarray) and x.shape == (size,) and x.dtype == np.float64
            and x.flags.c_contiguous and x.flags.aligned)


def _pointers(xs):
    # The lists in the solver own the arrays for the duration of each call.
    return (ct.c_void_p * len(xs))(*(x.ctypes.data for x in xs))


class _Vectors:
    def __init__(self, dll, threads, diag, shift):
        self.dll = dll
        self.n = diag.size
        self.threads = min(threads, max(1, self.n // 4096))
        self.diag = diag
        self.shift = shift

    def _partial(self, count):
        # Match the cache-line padding between thread rows in davidson.c.
        return np.zeros((self.threads, count + 8))

    def project(self, xs, x):
        sums = self._partial(len(xs))
        self.dll.davidson_project(self.n, self.threads, len(xs), _pointers(xs), x, sums)
        return sums[:, :len(xs)].sum(axis=0)

    def scale(self, x, norm2, out):
        self.dll.davidson_scale(self.n, self.threads, x, 1 / math.sqrt(norm2), out)

    def normalize(self, x, out, lindep):
        norm2 = self.project([x], x)[0]
        if not math.isfinite(norm2) or norm2 <= lindep:
            raise LinearDependencyError("Invalid or linearly dependent Davidson guess")
        self.scale(x, norm2, out)

    def restart(self, xs, ax, coeff, energy, x, hx):
        sums = self._partial(3)
        self.dll.davidson_restart(self.n, self.threads, len(xs), _pointers(xs), _pointers(ax),
                                  np.ascontiguousarray(coeff), energy, x, hx, sums)
        return sums[:, :3].sum(axis=0)

    def combine(self, xs, coeff, out=None):
        if out is None:
            out = np.empty_like(xs[0])
        self.dll.response_combine(self.n, self.threads, len(xs), _pointers(xs),
                                  np.ascontiguousarray(coeff), out)
        return out

    def ritz(self, xs, ax, coeff, energy, x, trial):
        m = len(xs)
        sums = self._partial(m + 2)
        self.dll.davidson_ritz(self.n, self.threads, m, _pointers(xs), _pointers(ax),
                               np.ascontiguousarray(coeff), energy, self.diag, self.shift,
                               None if x is None else x.ctypes.data, trial, sums)
        return sums[:, :m + 2].sum(axis=0)

    def orthogonalize(self, xs, trial, overlap, norm2, lindep):
        # Scaling commutes with projection. Test dependence relative to the
        # original preconditioned norm, then normalize only once at the end.
        for attempt in range(2):
            sums = self._partial(1)
            self.dll.davidson_orth(self.n, self.threads, len(xs), _pointers(xs),
                                   overlap, trial, sums)
            remaining = sums[:, 0].sum()
            if not math.isfinite(remaining):
                raise FloatingPointError("Non-finite Davidson trial vector")
            if remaining <= lindep * norm2:
                return False
            if attempt or remaining >= .5 * norm2:
                break
            # A large loss of norm can amplify projection roundoff.
            overlap = self.project(xs, trial)
        self.scale(trial, remaining, trial)
        return True


class _Step(Mapping):
    """Expose x0 on demand, without retaining the basis in saved callback records."""

    def __init__(self, make_x, **values):
        self._values = values
        self._values["x0"] = None
        self._make_x = make_x

    def __getitem__(self, key):
        if key == "x0" and self._values[key] is None:
            view = self._make_x()[None, :]
            view.flags.writeable = False
            self._values[key] = view
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __contains__(self, key):
        return key in self._values

    def __len__(self):
        return len(self._values)

    def notify(self, callback):
        try:
            callback(self)
        finally:
            self._make_x = None
            self._values.pop("x0", None)


def _solve(op, initial, vectors, *, tol, tol_residual, max_cycle, max_space, lindep,
           nroots=1, max_memory=linalg_helper.MAX_MEMORY, callback=None,
           verbose=logger.WARN, follow_state=linalg_helper.FOLLOW_STATE):
    log = logger.new_logger(None, logger.WARN if verbose is None else verbose)
    residual_tol = math.sqrt(tol) if tol_residual is None else tol_residual
    heff = np.empty((max_space, max_space))
    # Transfer ownership so the caller cannot pin the first basis vector
    # after its subspace has been discarded.
    trial = initial.pop()
    xs, ax = [], []
    energy = None
    coeff = None
    last_residual = math.inf

    for icyc in range(max_cycle):
        start = perf_counter()
        xs.append(trial)
        space = len(xs)
        hx = np.asarray(op(trial))
        if not _vector(hx, vectors.n):
            raise ValueError("Davidson Hv must return a contiguous real float64 CI vector")
        ax.append(hx)
        del hx
        after_hv = perf_counter()
        column = vectors.project(ax, trial)
        heff[space - 1, :space] = heff[:space, space - 1] = column
        w, v = scipy.linalg.eigh(heff[:space, :space])
        last_e, last_c = energy, coeff
        energy, coeff = w[0], v[:, 0]
        # PySCF's _sort_elast discards the energy match if the root changed.
        matched = space == 1 or abs(coeff[:-1] @ last_c) > .5
        de = energy if last_e is None or not matched else energy - last_e
        after_project = perf_counter()

        boundary = space == max_space and space > 1 and icyc + 1 < max_cycle
        x = None
        if boundary:
            # The restart kernel reads a full tile before writing either
            # output. Even follow_state only needs xs[:-1] after this point.
            # Never reuse an input that the operator returned by reference.
            if trial.flags.writeable and not any(np.shares_memory(trial, a) for a in ax):
                x = trial
            else:
                x = np.empty_like(trial)
        trial = np.empty_like(trial)
        if boundary:
            norm2, projected, r2 = vectors.restart(xs, ax, coeff, energy, x, trial)
            if not math.isfinite(norm2) or norm2 <= lindep or not math.isfinite(projected):
                raise LinearDependencyError("Invalid Davidson restart vector")
        else:
            sums = vectors.ritz(xs, ax, coeff, energy, x, trial)
            r2 = sums[-2]
        if not math.isfinite(r2):
            raise FloatingPointError("Non-finite Davidson residual")
        residual = math.sqrt(r2)
        after_ritz = perf_counter()

        converged = abs(de) < tol and residual < residual_tol
        done = converged or icyc + 1 == max_cycle or max_space == 1
        restore = follow_state and space > 3 and residual > 1 and residual > 3 * last_residual
        if not restore and r2 <= lindep:
            converged = residual < residual_tol
            done = True
        restarted = boundary and not done and not restore
        if restore and not done:
            # Keep the old basis through the optional lazy callback.
            vectors.combine(xs[:-1], last_c, trial)
            vectors.normalize(trial, trial, lindep)
        elif not done:
            if restarted:
                # Discard the old subspace *before* building the correction.
                # Keep x and Hx scaled identically, with no additional Hv.
                xs[:] = [x]
                ax[:] = [trial]
                vectors.scale(x, norm2, x)
                vectors.scale(trial, norm2, trial)
                heff[0, 0] = projected / norm2
                coeff = np.ones(1)
                trial = np.empty_like(x)
                sums = vectors.ritz(xs, ax, coeff, heff[0, 0], None, trial)
            t2 = sums[-1]
            if not math.isfinite(t2):
                raise FloatingPointError("Non-finite Davidson correction")
            if not vectors.orthogonalize(xs, trial, sums[:-2], t2, lindep):
                converged = residual < residual_tol
                done = True
        if done and x is None:
            x = vectors.combine(xs, coeff, trial)
        last_residual = residual
        end = perf_counter()
        timings = dict(hv_s=after_hv - start, project_s=after_project - after_hv,
                       ritz_s=after_ritz - after_project, orth_s=end - after_ritz,
                       wall_s=end - start)
        log.debug("davidson %d %d  |r|= %.6g  e= %.15g  de= %.5g  "
                  "Hv=%.6fs project=%.6fs Ritz=%.6fs orth=%.6fs total=%.6fs",
                  icyc, space, residual, energy, de, *timings.values())
        if callable(callback):
            step = _Step(lambda: x if x is not None else vectors.combine(xs, coeff),
                         icyc=icyc, space=space, _incore=True, e=w[:1], de=np.array([de]),
                         dx_norm=np.array([residual]), conv=np.array([converged]),
                         timings=timings, restarted=restarted)
            step.notify(callback)
        if done:
            break
        if restore:
            xs.clear()
            ax.clear()
            x = None
    return bool(converged), energy, x


class ParallelDavidson:
    """Keep the standard PySCF solver for options outside the single-root path."""

    davidson_storage = "incore"
    max_cycle = 9999
    conv_tol_residual = 1e-7
    conv_tol = 1e-10
    max_space = 20
    lindep = 1e-18

    def release_workspace(self):
        """Drop rebuildable Hv, determinant and density caches between solves."""
        for name in ("_sector", "_spin_maps", "_density_maps", "_rdm1_maps"):
            self.__dict__.pop(name, None)
        if "_plan" in self.__dict__:
            self._plan = None

    def make_rdm1(self, fcivec, norb, nelec, link_index=None):
        if link_index is None and not isinstance(self, direct_spin1_symm.FCISolver):
            from .density import make_rdm1
            result = make_rdm1(self, fcivec, norb, nelec)
            if result is not NotImplemented:
                return result
        return super().make_rdm1(fcivec, norb, nelec, link_index)

    def make_rdm12(self, fcivec, norb, nelec, link_index=None, reorder=True):
        if link_index is None and not isinstance(self, direct_spin1_symm.FCISolver):
            from .density import make_rdm12
            result = make_rdm12(self, fcivec, norb, nelec, reorder)
            if result is not NotImplemented:
                return result
        return super().make_rdm12(fcivec, norb, nelec, link_index, reorder)

    def spin_square(self, fcivec, norb, nelec):
        if not isinstance(self, direct_spin1_symm.FCISolver):
            from .spin import spin_square
            result = spin_square(self, fcivec, norb, nelec)
            if result is not NotImplemented:
                return result
        return super().spin_square(fcivec, norb, nelec)

    def make_precond(self, hdiag, pspaceig=None, pspaceci=None, addr=None):
        precond = super().make_precond(hdiag, pspaceig, pspaceci, addr)
        if pspaceig is None:
            precond._davidson_diag = (hdiag, self.level_shift)
        return precond

    def eig(self, op, x0=None, precond=None, **kwargs):
        if not callable(op):
            return super().eig(op, x0, precond, **kwargs)
        options = {"nroots", "tol", "tol_residual", "lindep", "max_cycle", "max_space",
                   "max_memory", "verbose", "follow_state", "callback"}
        diag, shift = getattr(precond, "_davidson_diag", (None, None))
        # Direct eig calls and PySCF kernel_ms1 use the same solver settings.
        max_space = kwargs.setdefault("max_space", self.max_space)
        max_cycle = kwargs.setdefault("max_cycle", self.max_cycle)
        kwargs.setdefault("tol", self.conv_tol)
        kwargs.setdefault("tol_residual", self.conv_tol_residual)
        kwargs.setdefault("lindep", self.lindep)
        memory = kwargs.get("max_memory", linalg_helper.MAX_MEMORY)
        mode = self.davidson_storage
        if mode not in ("auto", "incore", "outcore"):
            raise ValueError("davidson_storage must be auto, incore or outcore")
        verbose = kwargs.get("verbose")
        log = logger.new_logger(self, verbose)
        nroots = kwargs.setdefault("nroots", 1)
        if mode == "outcore":
            kwargs["max_memory"] = 0
            check_scratch("Davidson", log)
            return super().eig(op, x0, precond, **kwargs)

        supported = (nroots == 1 and not kwargs.keys() - options
                     and not linalg_helper.SORT_EIG_BY_SIMILARITY and max_space >= 1
                     and max_cycle >= 1 and isinstance(diag, np.ndarray)
                     and _vector(diag, diag.size) and diag.size)
        if supported:
            # max_memory is the remaining MB passed by kernel_ms1. Do not
            # subtract the process RSS a second time. Retain PySCF's margin.
            requested = min(max_space, max_cycle)
            limit = memory * 1e6 / diag.nbytes
            if limit <= 2 * requested + 3:
                capacity = math.ceil((limit - 3) / 2) - 1
                if capacity >= 2:
                    log.warn("Davidson reducing max_space from %d to %d for %.1f MB",
                             requested, capacity, memory)
                    requested = capacity
                elif mode == "incore":
                    raise MemoryError("Davidson cannot fit the minimum subspace in "
                                      f"{memory:.1f} MB with {diag.nbytes} bytes per vector")
                else:
                    log.warn("Davidson falling back to PySCF HDF5 for %.1f MB", memory)
                    check_scratch("Davidson", log)
                    return super().eig(op, x0, precond, **kwargs)
            kwargs["max_space"] = requested

        if callable(x0):
            x0 = x0()
        guess = x0[0] if isinstance(x0, (list, tuple)) and len(x0) == 1 else x0
        if not supported or not _vector(guess, diag.size):
            # Native davidson1 reserves four extra slots per additional root.
            first = x0[0] if isinstance(x0, (list, tuple)) else x0
            size = getattr(first, "nbytes", None)
            slots = 2 * (max_space + 4 * (nroots - 1)) + 3 * nroots
            if size is None or memory * 1e6 <= size * slots:
                if mode == "incore":
                    raise MemoryError("Cannot guarantee in-core native PySCF Davidson")
                check_scratch("Davidson", log)
            else:
                check_scratch("Davidson")
            return super().eig(op, x0, precond, **kwargs)
        log.info("Davidson in-core max_space=%d vector_bytes=%d budget=%.1f MB",
                 requested, diag.nbytes, memory)
        vectors = _Vectors(self._davidson_library, self.threads or lib.num_threads(), diag, shift)
        initial = [np.empty(diag.size)]
        vectors.normalize(guess, initial[0], kwargs["lindep"])
        del guess, x0
        self.converged, energy, ci = _solve(op, initial, vectors, **kwargs)
        return energy, ci


def with_parallel_davidson(solver, library=_DEFAULT_LIBRARY):
    """Attach the OpenMP single-root solver without changing the Hv provider."""
    solver._davidson_library = _load(Path(library).resolve())
    if not isinstance(solver, ParallelDavidson):
        # PySCF 2.12/2.14 CASBase and CASSCF shadow FCI class defaults
        # with instance attributes. Keep non-default settings on attachment.
        attrs = vars(solver)
        if {"max_cycle", "conv_tol", "lindep"} <= attrs.keys():
            if attrs["max_cycle"] in (50, 200):
                del attrs["max_cycle"]
            if attrs["conv_tol"] == 1e-8:
                del attrs["conv_tol"]
            if attrs["lindep"] == 1e-12:
                del attrs["lindep"]
        lib.set_class(solver, (ParallelDavidson, type(solver)))
    return solver
