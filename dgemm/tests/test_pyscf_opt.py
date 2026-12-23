"""Check optimized CI products and their use in the shared CASSCF driver."""

from importlib.util import find_spec
import math
from pathlib import Path
import unittest
from unittest.mock import patch


library = Path(__file__).resolve().parents[1] / "third_party/pyscf_opt/build/libpyscf_opt_fci.so"
davidson = library.parents[2] / "pyscf/build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(library.is_file() and find_spec("pyscf"), "Build pyscf_opt and install PySCF")
class SymmetryContraction(unittest.TestCase):
    def test_large_sector(self):
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver
        from third_party.pyscf_opt.casscf import SymmetryFCISolver

        # Cr2 CAS(12,24) in Ag. Only build string indices, without allocating CI vectors.
        labels = [6, 7, 0, 0, 1, 0, 5, 6, 7, 0, 2, 3, 4, 5, 5, 5, 2, 3, 0, 6, 7, 0, 5, 0]
        space = SymmetryFCISolver()._space(24, (6, 6), labels, 0)
        self.assertEqual(space.size, 2264555002)
        self.assertLess(max(a.size * b.size for a, b in space.blocks), 2**31)
        with self.assertRaisesRegex(OverflowError, "32-bit CI offsets"):
            FCISolver()._space(24, (6, 6), labels, 0)

    def test_tiles(self):
        import numpy as np
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from third_party.pyscf_opt import contract_2e
        from third_party.pyscf_opt._library import libfci
        from third_party.pyscf_opt.casscf import SymmetryFCISolver

        rng = np.random.default_rng(2026)
        # The first three cases cross the 160, 320 and 480 column boundaries.
        # The last case has empty irreps and one-sided intermediate blocks.
        for labels, nelec, sector in (
                ([0] * 12, (2, 5), 0),
                ([0] * 11, (2, 5), 0),
                ([0, 1] * 6 + [0], (2, 5), 1),
                ([0, 1, 2, 4], (1, 2), 7)):
            with self.subTest(labels=labels, nelec=nelec, sector=sector):
                n = len(labels)
                sym = np.asarray(labels, dtype=np.int32)
                pairs = (sym[:, None] ^ sym)[np.tril_indices(n)]
                eri = rng.normal(size=(pairs.size, pairs.size))
                eri = (eri + eri.T) * (pairs[:, None] == pairs)
                idx = np.concatenate(direct_spin1_symm.sym_allowed_indices(nelec, sym, sector))
                ci = rng.normal(size=idx.size)
                ci /= np.linalg.norm(ci)
                ci.setflags(write=False)
                links = direct_spin1._unpack(n, nelec, None)
                full = np.zeros(tuple(len(index) for index in links))
                full.ravel()[idx] = ci
                ref = np.asarray(direct_spin1.contract_2e(eri, full, n, nelec)).ravel()[idx]
                self.assertGreater(np.linalg.norm(ref), 0)
                solver = SymmetryFCISolver()
                solver.orbsym, solver.wfnsym = sym, sector
                kernel = libfci.FCIcontract_2e_symm1
                with patch.object(libfci, "FCIcontract_2e_symm1", wraps=kernel) as call:
                    for fn, table in ((contract_2e, links), (solver.contract_2e, None),
                                      (solver.contract_2e, links)):
                        call.reset_mock()
                        actual = fn(eri, ci, n, nelec, table, sym, sector)
                        self.assertEqual(call.call_count, 1)
                        src, dst = call.call_args.args[1:3]
                        self.assertEqual((src.value, dst.value), (ci.ctypes.data, actual.ctypes.data))
                        np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=1e-12)
                plan = solver._sector.hv_links
                eri *= -.25
                actual = solver.contract_2e(eri, ci, n, nelec)
                self.assertIs(plan, solver._sector.hv_links)
                np.testing.assert_allclose(actual, -.25 * ref, atol=1e-12, rtol=1e-12)
                np.testing.assert_array_equal(ci, full.ravel()[idx])

    def test_sector_layout(self):
        import numpy as np
        from third_party.pyscf_opt import contract_2e

        eri = np.eye(6)
        for ci in (np.zeros((3, 3)), np.zeros(18)[::2], np.zeros(8)):
            with self.assertRaises(ValueError):
                contract_2e(eri, ci, 3, (1, 1), orbsym=[0, 0, 0])
        with self.assertRaises(TypeError):
            contract_2e(eri, np.zeros(9, dtype=np.float32), 3, (1, 1), orbsym=[0, 0, 0])

    @unittest.skipUnless(davidson.is_file(), "Build pyscf_davidson")
    def test_casscf(self):
        import numpy as np
        from pyscf import gto, mcscf, scf
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from scripts.casscf import with_pyscf_opt
        from third_party.pyscf.davidson import ParallelDavidson
        from third_party.pyscf.direct_spin1_symm_packed import _Sector, with_packed_ci
        from third_party.pyscf.response import ParallelResponse
        from third_party.pyscf_opt._library import libfci

        for symmetry, entry in ((False, "FCIcontract_2e_spin1"), ("C2v", "FCIcontract_2e_symm1")):
            with self.subTest(symmetry=symmetry):
                atom = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587" if symmetry else "Li 0 0 0; H 0 0 1.595"
                mol = gto.M(atom=atom, basis="sto-3g", symmetry=symmetry, verbose=0)
                mf = scf.RHF(mol).run()
                active = (4, 4) if symmetry else (2, 2)
                mc = with_pyscf_opt(mcscf.CASSCF(mf, *active))
                ref = with_packed_ci(mcscf.CASSCF(mf, *active), davidson_library=davidson)
                for calc in (ref, mc):
                    calc.conv_tol = 1e-7
                    solver = calc.fcisolver
                    self.assertIsInstance(calc, ParallelResponse)
                    self.assertIsInstance(solver, ParallelDavidson)
                    self.assertEqual(Path(solver._davidson_library._name), davidson)
                    self.assertEqual((solver.davidson_storage, solver.max_cycle, solver.max_space,
                                      solver.conv_tol, solver.conv_tol_residual, solver.lindep),
                                     ("incore", 9999, 20, 1e-10, 1e-7, 1e-18))
                with patch.object(libfci, entry, wraps=getattr(libfci, entry)) as call, \
                        patch.object(_Sector, "pack", side_effect=AssertionError("Repacked CI")), \
                        patch.object(_Sector, "unpack", side_effect=AssertionError("Expanded CI")):
                    ref.kernel()
                    call.assert_not_called()
                    mc.kernel()
                    self.assertGreater(call.call_count, 1)
                for calc in (ref, mc):
                    self.assertTrue(calc.converged and calc.fcisolver.converged)
                self.assertEqual(mc.ci.shape, ref.ci.shape)
                self.assertEqual(mc.ci.ndim, 1 if symmetry else 2)
                self.assertAlmostEqual(mc.e_tot, ref.e_tot, places=9)

                # The core/active energy split depends on the optimized orbitals.
                # Check the final state with full-space PySCF on the same orbitals.
                ci = mc.ci
                if symmetry:
                    idx = direct_spin1_symm.sym_allowed_indices(
                        mc.nelecas, mc.fcisolver.orbsym, mc.fcisolver.wfnsym)
                    ci = np.zeros(tuple(math.comb(mc.ncas, k) for k in mc.nelecas))
                    ci.ravel()[np.concatenate(idx)] = mc.ci
                h1, core = mc.get_h1eff()
                g = direct_spin1.absorb_h1e(h1, mc.get_h2eff(), mc.ncas, mc.nelecas, .5)
                image = direct_spin1.contract_2e(g, ci, mc.ncas, mc.nelecas)
                energy = np.vdot(ci, image)
                self.assertAlmostEqual(energy, mc.e_cas, places=10)
                self.assertAlmostEqual(energy + core, mc.e_tot, places=10)
                self.assertLess(np.linalg.norm(image - mc.e_cas * ci), mc.fcisolver.conv_tol_residual)
