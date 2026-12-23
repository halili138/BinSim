#!/usr/bin/env python3
r"""Run CASSCF with packed Abelian CI and PySCF, pyscf_opt or BinSim Hv.

With PySCF installed, the default calculation needs no BinSim library:

    python scripts/casscf.py --molecule h2o --ncas 4 --nelecas 4 --symmetry C2v

For the optimized PySCF contraction and the parallel CASSCF driver:

    cmake -S third_party/pyscf -B third_party/pyscf/build-casscf -DCMAKE_BUILD_TYPE=Release
    cmake --build third_party/pyscf/build-casscf --target pyscf_davidson --parallel
    cmake -S third_party/pyscf_opt -B third_party/pyscf_opt/build -DBLA_VENDOR=OpenBLAS
    cmake --build third_party/pyscf_opt/build --parallel
    python scripts/casscf.py --backend pyscf_opt --molecule h2o --ncas 4 --nelecas 4 --symmetry C2v

For optional BinSim Hv, build on an AVX-512 host with OpenBLAS and LAPACKE:

    cmake -S third_party/pyscf -B third_party/pyscf/build-casscf \
        -DPYSCF_ENABLE_BINSIM=ON -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="-march=native"
    cmake --build third_party/pyscf/build-casscf --target binsim_casscf
    python scripts/casscf.py --molecule lih --ncas 3 --nelecas 2 --symmetry C2v --backend binsim

For Python use, set OMP_PLACES=cores, OMP_PROC_BIND=close, OMP_DYNAMIC=FALSE
and OMP_NUM_THREADS before starting Python. Attach before any solver wrappers:

    mc = with_binsim(mcscf.CASSCF(mf, ncas, nelecas))
    mc.kernel()
    print(mc.fcisolver.binsim_stats)

The solver owns one mutable plan. Use separate solvers for concurrent runs.
"""

import argparse
import ctypes as ct
from functools import partial
import math
import os
from pathlib import Path
import sys
import weakref

if __name__ == "__main__":
    # OpenMP reads these at library load time. Leave importing applications alone.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf
from pyscf.fci import direct_spin1

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.molecule_inputs import GROUPS, geometry
from third_party.pyscf._openmp import open_library
from third_party.pyscf.direct_spin1_symm_packed import FCISolver as PackedFCI, with_packed_ci


DEFAULT_LIBRARY = Path(__file__).resolve().parents[1] / "third_party/pyscf/build-casscf/libbinsim_casscf.so"
DEFAULT_DAVIDSON = DEFAULT_LIBRARY.with_name("libpyscf_davidson.so")


def _load_library(path):
    try:
        dll = open_library(str(Path(path).resolve()))
    except OSError as error:
        raise RuntimeError(f"Cannot load BinSim Hv ({error}). Build the binsim_casscf "
                           "target or specify --library.") from error
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    labels = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
    handle = ct.c_void_p
    dll.binsim_casscf_create.argtypes = [ct.POINTER(handle), ct.c_int, ct.c_int, ct.c_int,
                                        ct.c_int, labels, ct.c_int]
    dll.binsim_casscf_update.argtypes = [handle, array, array]
    dll.binsim_casscf_apply.argtypes = [handle, array, array, ct.c_size_t]
    dll.binsim_casscf_destroy.argtypes = [handle]
    dll.binsim_casscf_destroy.restype = None
    for fn in (dll.binsim_casscf_create, dll.binsim_casscf_update, dll.binsim_casscf_apply):
        fn.restype = ct.c_char_p
    return dll


def _check(error):
    if error:
        raise RuntimeError(error.decode())


class _Plan:
    def __init__(self, dll, key):
        self.key = key
        norb, nelec, labels, sector, threads = key
        self.dll = dll
        self.handle = ct.c_void_p()
        _check(dll.binsim_casscf_create(ct.byref(self.handle), norb, *nelec, sector,
                                        np.asarray(labels, dtype=np.uint64), threads))
        weakref.finalize(self, dll.binsim_casscf_destroy, self.handle)
        self.eri = None

    def update(self, eri):
        # PySCF may reuse the same array with different contents. Keep a private
        # snapshot of the small integral tensor, never a copy of the CI vector.
        if self.eri is not None and np.array_equal(eri, self.eri):
            return False
        norb = self.key[0]
        packed = ao2mo.restore(4, eri, norb)
        if not np.isfinite(packed).all() or not np.allclose(packed, packed.T, atol=1e-12, rtol=1e-12):
            raise ValueError("BinSim requires finite real integrals symmetric under pair exchange")
        # contract_2e receives g multiplying E_pq E_rs, including the absorbed
        # h1. Normal ordering gives V = 2g and h_ps = sum_q g_pqqs. PySCF
        # accounts for the inactive core and nuclear offset outside this Hv.
        two = ao2mo.restore(1, packed + packed.T, norb)
        one = np.ascontiguousarray(0.5 * np.einsum("pqqs->ps", two))
        self.eri = None
        _check(self.dll.binsim_casscf_update(self.handle, one, two))
        self.eri = eri.copy()
        return True

    def apply(self, ci):
        result = np.empty_like(ci)
        _check(self.dll.binsim_casscf_apply(self.handle, ci, result, ci.size))
        return result


class _BinSimMixin:
    def __init__(self, mol=None, library=DEFAULT_LIBRARY):
        super().__init__(mol)
        self._dll = _load_library(library)
        self._plan = None
        self._stats = dict(plan_builds=0, integral_updates=0, hv_calls=0)

    @property
    def binsim_stats(self):
        return self._stats.copy()

    def _apply_hv(self, eri, fcivec, norb, nelec, labels, sector):
        if np.iscomplexobj(eri) or np.iscomplexobj(fcivec):
            raise TypeError("BinSim CASSCF supports real integrals and CI vectors only")
        key = (norb, nelec, labels, sector, self.threads or lib.num_threads())
        if self._plan is None or self._plan.key != key:
            self._plan = None
            self._plan = _Plan(self._dll, key)
            self._stats["plan_builds"] += 1
        if self._plan.update(np.asarray(eri, dtype=np.float64)):
            self._stats["integral_updates"] += 1
        result = self._plan.apply(np.ascontiguousarray(fcivec, dtype=np.float64))
        self._stats["hv_calls"] += 1
        return result


class BinSimFCI(_BinSimMixin, direct_spin1.FCISolver):
    """Real spin-resolved FCI with BinSim Hv."""

    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None):
        nelec = tuple(map(int, direct_spin1._unpack_nelec(nelec, self.spin)))
        if not 1 <= norb <= 63 or len(nelec) != 2 or not all(0 <= n <= norb for n in nelec):
            raise ValueError("Invalid active space for BinSim CASSCF")
        result = self._apply_hv(eri, fcivec, norb, nelec, (0,) * norb, 0)
        return result.view(direct_spin1.FCIvector)


class BinSimSymmetryFCI(_BinSimMixin, PackedFCI):
    """PySCF's packed CI solver with only the Hv operation replaced."""

    _max_hv_size = None  # The external Hv takes size_t CI offsets.

    def _contract_packed(self, eri, ci, space, link_index):
        labels, nelec, sector = space.key
        return self._apply_hv(eri, ci, space.norb, nelec, labels, sector)


def with_binsim(mc, library=DEFAULT_LIBRARY):
    """Attach BinSim to a restricted PySCF CASSCF object and return it."""
    davidson = Path(library).resolve().with_name("libpyscf_davidson.so")
    if not davidson.is_file():
        lib.logger.warn(mc.fcisolver, "Missing %s, using installed PySCF Davidson", davidson)
        davidson = None
    return with_packed_ci(mc, spin1=partial(BinSimFCI, library=library),
                          spin1_symm=partial(BinSimSymmetryFCI, library=library),
                          davidson_library=davidson)


def with_pyscf_opt(mc, davidson_library=DEFAULT_DAVIDSON):
    """Use the optimized contraction in the shared parallel CASSCF driver."""
    from third_party.pyscf_opt.casscf import FCISolver, SymmetryFCISolver
    return with_packed_ci(mc, spin1=FCISolver, spin1_symm=SymmetryFCISolver,
                          davidson_library=davidson_library)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    system = parser.add_mutually_exclusive_group()
    system.add_argument("--molecule", default="lih", help="Name from molecule_inputs.py (default: lih)")
    system.add_argument("--atom", help="PySCF atom string or XYZ path, in Angstrom")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0, help="Nalpha - Nbeta")
    parser.add_argument("--symmetry", choices=GROUPS, default="C1")
    parser.add_argument("--ncas", type=int, default=2, help="Number of active orbitals")
    parser.add_argument("--nelecas", type=int, default=2, help="Total number of active electrons")
    parser.add_argument("--backend", choices=("pyscf", "pyscf_opt", "binsim"), default="pyscf")
    parser.add_argument("--library", type=Path,
                        help="libbinsim_casscf.so for binsim, libpyscf_davidson.so for PySCF backends")
    parser.add_argument("--conv-tol", type=float, default=1e-8)
    parser.add_argument("--verbose", type=int, default=3)
    args = parser.parse_args()

    mol = gto.M(atom=args.atom or geometry(args.molecule.lower()), unit="Angstrom", basis=args.basis,
                spin=args.spin, charge=args.charge, symmetry=False if args.symmetry == "C1" else args.symmetry,
                verbose=args.verbose)
    core = mol.nelectron - args.nelecas
    if (core < 0 or core % 2 or args.ncas < 1 or core // 2 + args.ncas > mol.nao_nr()
            or not all(0 <= n - core // 2 <= args.ncas for n in mol.nelec)):
        parser.error("Active electrons and orbitals are incompatible with the molecule and spin")
    mf = scf.ROHF(mol) if args.spin else scf.RHF(mol)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    mc = mcscf.CASSCF(mf, args.ncas, args.nelecas)
    mc.conv_tol = args.conv_tol
    if args.backend == "binsim":
        with_binsim(mc, args.library or DEFAULT_LIBRARY)
    elif args.backend == "pyscf_opt":
        with_pyscf_opt(mc, args.library or DEFAULT_DAVIDSON)
    else:
        with_packed_ci(mc, davidson_library=args.library)
    mc.kernel()
    ci_converged = bool(np.all(mc.fcisolver.converged))
    print(f"backend={args.backend} converged={mc.converged} ci_converged={ci_converged} "
          f"E_tot={mc.e_tot:.14f} E_cas={mc.e_cas:.14f}")
    if isinstance(mc.fcisolver, PackedFCI):
        full = math.prod(math.comb(mc.ncas, n) for n in mc.nelecas)
        print(f"ci_size={mc.ci.size} full_ci_size={full} wfnsym={mc.fcisolver.wfnsym}")
    if args.backend == "binsim":
        print(" ".join(f"{k}={v}" for k, v in mc.fcisolver.binsim_stats.items()))
    if not ci_converged:
        raise RuntimeError("Final CI solve did not converge")
    if not mc.converged:
        raise RuntimeError("CASSCF did not converge")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"casscf: {error}") from error
