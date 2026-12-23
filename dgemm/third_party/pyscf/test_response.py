"""Compare the real CI response subspace against installed PySCF."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class Response(unittest.TestCase):
    def setUp(self):
        from pyscf import gto, mcscf, scf
        from third_party.pyscf.davidson import with_parallel_davidson
        from third_party.pyscf.response import ParallelResponse, with_parallel_response

        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol)
        if getattr(mf, "_chkfile", None) is not None:
            self.addCleanup(mf._chkfile.close)
        mc = mcscf.CASSCF(mf, 2, 2)
        self.reference = mc.solve_approx_ci
        self.reference_update = mc.update_casdm
        self.solver = with_parallel_davidson(mc.fcisolver)
        self.solver.pspace_size = 0
        self.solver.threads = 2
        self.mc = with_parallel_response(mc)
        self.assertIsInstance(self.mc, ParallelResponse)

        # A diagonal operator exercises both CI shapes and SIMD tails
        # without allocating a large Hamiltonian or requiring BinSim.
        self.diag = np.linspace(-1., 1., 8211)
        self.solver.absorb_h1e = lambda h1, *args: h1
        self.solver.contract_2e = Mock(side_effect=lambda h, x, *args: h * x.ravel())

    def test_projected_solution(self):
        from pyscf.mcscf import mc1step

        x = np.random.default_rng(2026).normal(size=self.diag.size)
        x /= np.linalg.norm(x)
        original = x.copy()
        for space, ci0 in ((1, x), (4, x.reshape(3, -1)), (7, x)):
            with self.subTest(space=space):
                self.mc.ci_response_space = space
                args = (self.diag, None, ci0, .31, -.07, {})
                expected, gradient = self.reference(*args)
                self.solver.contract_2e.reset_mock()
                with patch.object(mc1step.CASSCF, "solve_approx_ci", side_effect=AssertionError):
                    ci, g = self.mc.solve_approx_ci(*args)
                self.assertEqual(self.solver.contract_2e.call_count, space)
                np.testing.assert_array_equal(x, original)
                np.testing.assert_allclose(g, gradient, atol=1e-14, rtol=1e-14)
                sign = np.sign(ci @ expected)
                self.assertLess(np.linalg.norm(ci - sign * expected), 1e-9)

    def test_early_stop_and_full_response(self):
        x = np.zeros_like(self.diag)
        x[-1] = 1.
        args = (self.diag, None, x, .25, 1., {})
        self.mc.ci_response_space = 7
        ci, g = self.mc.solve_approx_ci(*args)
        self.solver.contract_2e.assert_called_once()
        np.testing.assert_allclose(abs(ci), x)
        np.testing.assert_allclose(g, .25 * x)

        self.mc.ci_response_space = 8
        self.solver.kernel = Mock(return_value=(1., x))
        ci, g = self.mc.solve_approx_ci(*args)
        self.solver.kernel.assert_called_once()
        self.assertIs(ci, x)
        np.testing.assert_allclose(g, .25 * x)

    def test_gradient_storage_and_norm(self):
        from third_party.pyscf.mc1step import ResponseEnv

        x = np.random.default_rng(468).normal(size=self.diag.size)
        x /= np.linalg.norm(x)
        for space, shift in ((1, 0.), (4, 0.), (4, .25)):
            self.mc.ci_response_space = space
            self.solver.contract_2e.reset_mock()
            env = ResponseEnv()
            args = (self.diag, None, x, shift, -.07, env)
            ci, g = self.mc.solve_approx_ci(*args)
            if space > 1:
                trial = self.solver.contract_2e.call_args_list[1].args[1]
                self.assertEqual(np.shares_memory(trial, g), shift == 0.)
            np.testing.assert_allclose(g, (self.diag + .07 + shift) * x, atol=1e-15)
            self.assertAlmostEqual(env.norm_gci, np.linalg.norm(g), places=14)
            self.assertFalse(np.shares_memory(ci, g))
            self.assertFalse(np.shares_memory(g, x))

    def test_response_releases_images(self):
        refs = []

        def contract(h, v, *args):
            if refs:
                self.assertIsNone(refs[-1]())
            image = h * v.ravel()
            image.flags.writeable = False
            refs.append(weakref.ref(image))
            return image

        self.solver.contract_2e = contract
        self.mc.ci_response_space = 7
        x = np.ones_like(self.diag) / np.sqrt(self.diag.size)
        ci, g = self.mc.solve_approx_ci(self.diag, None, x, .25, -.07, {})
        self.assertEqual(len(refs), 7)
        self.assertIsNone(refs[-1]())
        self.mc.ci_grad_trust_region = 0.
        result = self.mc._check_ci_step(x, ci, g)
        self.assertTrue(np.shares_memory(ci, result))
        np.testing.assert_allclose(result, (x + g) / np.linalg.norm(x + g), atol=1e-14)

    def test_update_casdm(self):
        from pyscf.fci.direct_spin1 import FCIvector
        from pyscf.mcscf import mc1step

        rng = np.random.default_rng(2026)
        x = rng.normal(size=self.diag.size)
        x /= np.linalg.norm(x)
        ci0 = x.reshape(3, -1).view(FCIvector)
        original = ci0.copy()
        mc = self.mc
        mc.ncore = 1
        mc.ci_response_space = 4
        mc.get_hcore = Mock(return_value=np.diag([-2., -.5, .7]))
        mc._scf.get_jk = Mock(return_value=(np.eye(3), np.eye(3)))
        mc._exact_paaa = Mock(return_value=rng.normal(size=(3, 2, 2, 2)))
        eris = SimpleNamespace(vhf_c=np.eye(3), ppaa=rng.normal(size=(3, 3, 2, 2)),
                               papa=rng.normal(size=(3, 2, 3, 2)))
        self.solver.absorb_h1e = Mock(return_value=self.diag)
        self.solver.make_rdm12 = Mock(return_value=(None, None))
        args = (np.eye(3), np.linalg.qr(rng.normal(size=(3, 3)))[0], ci0, -.07, eris)
        for dep4, trust in ((False, 0.), (True, 100.)):
            with self.subTest(with_dep4=dep4, trust=trust):
                mc.with_dep4 = dep4
                mc.ci_grad_trust_region = trust
                _, _, ref_g, ref_ci = self.reference_update(*args)
                ref_h = self.solver.absorb_h1e.call_args.args[:2]
                with patch.object(mc1step.CASSCF, "update_casdm", side_effect=AssertionError):
                    _, _, g, ci = mc.update_casdm(*args)
                for h, expected in zip(self.solver.absorb_h1e.call_args.args[:2], ref_h):
                    np.testing.assert_allclose(h, expected, atol=1e-13)
                self.assertIs(type(ci), type(ref_ci))
                self.assertIs(type(g), type(ref_g))
                np.testing.assert_allclose(g, ref_g, atol=1e-13)
                np.testing.assert_allclose(ci, ref_ci, atol=1e-13)
                np.testing.assert_array_equal(ci0, original)
                if trust == 0:
                    corrected = x + g
                    np.testing.assert_allclose(ci, corrected / np.linalg.norm(corrected), atol=1e-13)

    def test_custom_update_is_untouched(self):
        from pyscf.mcscf import mc1step
        from third_party.pyscf.response import ParallelResponse, with_parallel_response

        mc = mc1step.CASSCF(self.mc._scf, 2, 2)
        mc.update_casdm = Mock()
        self.assertNotIsInstance(with_parallel_response(mc), ParallelResponse)

    def test_response_storage(self):
        from pyscf import lib
        from third_party.pyscf.response import _response_blocks

        self.mc.ci_response_space = 6
        x = np.ones_like(self.diag) / np.sqrt(self.diag.size)
        args = (self.diag, None, x, .23, -.07, {})
        ci, g = self.mc.solve_approx_ci(*args)
        self.mc.max_memory = 0
        with self.assertRaisesRegex(MemoryError, "CI response"):
            self.mc.solve_approx_ci(*args)

        paths = []
        def inspect_blocks(xs, n, disk):
            self.assertIsNotNone(disk)
            if len(xs) >= 4:
                self.assertFalse(isinstance(xs[1], np.ndarray))
                paths.append(Path(disk.filename))
            yield from _response_blocks(xs, n, disk)

        for mode in ("auto", "outcore"):
            self.solver.davidson_storage = mode
            self.mc.max_memory = 0
            with self.assertRaisesRegex(MemoryError, "resident CI response"):
                self.mc.solve_approx_ci(*args)
            self.mc.max_memory = 10. + 3.5 * x.nbytes / 1e6
            with patch("third_party.pyscf.response._response_blocks", inspect_blocks), \
                    patch.object(lib, "current_memory", return_value=(10., 0.)):
                actual, grad = self.mc.solve_approx_ci(*args)
            self.assertTrue(paths)
            self.assertFalse(any(path.exists() for path in paths))
            paths.clear()
            np.testing.assert_allclose(grad, g, atol=1e-14)
            np.testing.assert_allclose(actual, ci, atol=1e-11)
        with patch.object(lib.param, "TMPDIR", "/dev/shm"):
            with self.assertRaisesRegex(RuntimeError, "requires disk storage"):
                self.mc.solve_approx_ci(*args)
