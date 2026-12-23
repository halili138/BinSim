"""Check single-root CASSCF when the orbital rotation space is empty."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libbinsim_casscf.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build binsim_casscf and install PySCF")
class FixedOrbitals(unittest.TestCase):
    def make_solver(self, symmetry=False):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim

        mol = gto.M(atom="H 0 0 0; H 0 0 1.2", basis="6-31g", symmetry=symmetry, verbose=0)
        mf = scf.RHF(mol)
        if getattr(mf, "_chkfile", None) is not None:
            self.addCleanup(mf._chkfile.close)
        mf.run()
        mc = with_binsim(mcscf.CASSCF(mf, mol.nao, mol.nelec))
        mc.chkfile = None
        mc.conv_tol = 1e-10
        return mc

    def test_initial_ci_is_final(self):
        from pyscf import lib, mcscf
        from third_party.pyscf import davidson

        for symmetry in (False, "D2h"):
            with self.subTest(symmetry=symmetry), TemporaryDirectory() as tmp:
                mc = self.make_solver(symmetry)
                ref = mcscf.CASSCF(mc._scf, mc.ncas, mc.nelecas)
                ref.chkfile = None
                ref.conv_tol = 1e-10
                ref.kernel()
                mc.chkfile = str(Path(tmp) / "result.chk")
                solver = mc.fcisolver
                self.assertEqual(solver.davidson_storage, "incore")
                with patch.object(mc, "casci", wraps=mc.casci) as solve, \
                        patch.object(davidson, "_solve", wraps=davidson._solve) as davidson_solve, \
                        patch.object(mc, "rotate_orb_cc", side_effect=AssertionError), \
                        patch.object(solver, "make_rdm12", side_effect=AssertionError), \
                        patch.object(solver, "make_rdm1", wraps=solver.make_rdm1) as density:
                    e, _, ci, mo, eps = mc.kernel(callback=self.fail)
                solve.assert_called_once()
                davidson_solve.assert_called_once()
                settings = davidson_solve.call_args.kwargs
                for key, value in dict(max_cycle=9999, max_space=20, tol=1e-10,
                                       tol_residual=1e-7, lindep=1e-18).items():
                    self.assertEqual(settings[key], value)
                density.assert_called_once()
                self.assertTrue(ref.converged and mc.converged and solver.converged)
                self.assertEqual(solver.binsim_stats["plan_builds"], 1)
                self.assertEqual(solver.binsim_stats["integral_updates"], 1)
                self.assertAlmostEqual(e, ref.e_tot, places=10)
                self.assertEqual(ci.ndim, 1 if symmetry else 2)
                np.testing.assert_allclose(mo, ref.mo_coeff, atol=1e-12)
                np.testing.assert_allclose(eps, ref.mo_energy, atol=1e-6)
                dm = lib.chkfile.load(mc.chkfile, "mcscf/casdm1")
                np.testing.assert_allclose(dm, solver.make_rdm1(ci, mc.ncas, mc.nelecas), atol=1e-12)
                h1, core = mc.get_h1eff(mo)
                h2 = solver.absorb_h1e(h1, mc.get_h2eff(mo), mc.ncas, mc.nelecas, .5)
                hx = solver.contract_2e(h2, ci, mc.ncas, mc.nelecas)
                self.assertLess(np.linalg.norm(hx - (e - core) * ci), 1e-7)

    def test_no_density_needed(self):
        mc = self.make_solver()
        mc.canonicalization = False
        with patch.object(mc.fcisolver, "make_rdm1", side_effect=AssertionError), \
                patch.object(mc.fcisolver, "make_rdm12", side_effect=AssertionError):
            self.assertIsNone(mc.mc1step()[-1])
        self.assertTrue(mc.converged)

    def test_unconverged_ci_continues(self):
        mc = self.make_solver()
        mc.fcisolver.max_cycle = 1
        mc.max_cycle_macro = 1
        mc.conv_tol = 1.
        with patch.object(mc, "casci", wraps=mc.casci) as solve:
            mc.kernel()
        self.assertEqual(solve.call_count, 2)
        self.assertFalse(mc.fcisolver.converged)
        self.assertFalse(mc.converged)

    def test_rotation_conditions(self):
        from third_party.pyscf.mc1step import _fixed_orbitals

        mc = self.make_solver()
        nmo = mc.mo_coeff.shape[1]
        self.assertTrue(_fixed_orbitals(mc, nmo))
        for key in ("natorb", "internal_rotation", "with_solvent"):
            with patch.object(mc, key, True, create=True):
                self.assertFalse(_fixed_orbitals(mc, nmo))
        mc.ncas -= 1
        self.assertFalse(_fixed_orbitals(mc, nmo))
        mc.frozen = [nmo - 1]
        self.assertTrue(_fixed_orbitals(mc, nmo))

    def test_keyframe_reuses_only_current_response(self):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim

        mol = gto.M(atom="N 0 0 0; N 0 0 1.30", basis="cc-pvdz", verbose=0)
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.kernel()
        mc = with_binsim(mcscf.CASSCF(mf, 8, 8))
        mc.max_cycle_macro = 2
        mc.chkfile = None
        f = mc.fcisolver
        history = []

        def observe(env):
            if env["keyframe"].ready:
                self.assertIsNotNone(env["keyframe"].partials)
                history.append(env["imacro"])

        with patch.object(f, "make_rdm12", wraps=f.make_rdm12) as density:
            e = mc.kernel(callback=observe)[0]
        self.assertGreater(len(history), 1)
        self.assertEqual(density.call_count, 3 + len(history))
        self.assertEqual(f.binsim_stats["plan_builds"], 1)

        # Compare against a fresh run that recomputes the keyframe after
        # yielding, including the final microstep with no resumed generator.
        ref = with_binsim(mcscf.CASSCF(mf, 8, 8))
        ref.max_cycle_macro = 2
        ref.chkfile = None
        with patch.object(ref, "gen_g_hop", wraps=ref.gen_g_hop), \
                patch.object(ref.fcisolver, "make_rdm12", wraps=ref.fcisolver.make_rdm12) as density:
            expected = ref.kernel()[0]
        self.assertGreater(density.call_count, 3 + len(history))
        self.assertAlmostEqual(e, expected, places=9)

    def test_nonfixed_requires_converged_ci(self):
        from pyscf import mcscf
        from scripts.casscf import with_binsim

        mc = with_binsim(mcscf.CASSCF(self.make_solver()._scf, 2, 2))
        mc.chkfile = None
        mc.max_cycle_micro = mc.max_cycle_macro = 1
        mc.fcisolver.max_cycle = 1
        # Make every orbital convergence criterion pass.
        mc.conv_tol = mc.conv_tol_grad = 100.
        mc.small_rot_tol = 0.
        mc.kernel()
        self.assertFalse(mc.fcisolver.converged)
        self.assertFalse(mc.converged)

    def test_no_unused_last_hessian(self):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim

        mol = gto.M(atom="Li 0 0 0; H 0 0 1.60", basis="6-31g", verbose=0)
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.kernel()
        mc = with_binsim(mcscf.CASSCF(mf, 3, 2))
        mc.chkfile = None
        mc.ah_max_cycle = mc.max_cycle_macro = 1
        mc.kf_interval = 10
        with patch.object(mc, "update_jk_in_ah", wraps=mc.update_jk_in_ah) as jk:
            mc.kernel()
        jk.assert_called_once()
