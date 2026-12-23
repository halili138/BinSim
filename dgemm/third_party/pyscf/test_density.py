"""Elementwise checks against the installed direct_spin1 RDM kernels."""

from importlib.util import find_spec
import math
from pathlib import Path
import unittest
import weakref
from unittest.mock import patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class Density(unittest.TestCase):
    def test_workspace_limit(self):
        from pyscf import lib
        from pyscf.fci import direct_spin1
        from third_party.pyscf.density import _gram

        solver = direct_spin1.FCISolver()
        solver.threads = 4
        ci = np.empty((128, 128))
        links = np.empty((128, 8, 3), dtype=np.int32)
        workers = []

        def record(*args):
            workers.append(args[-3])
            self.assertEqual(args[-2].shape[0], args[-3])

        with patch.object(lib, "current_memory", return_value=(10., 0.)):
            for mb in (10., 10.016, 11.):
                solver.max_memory = mb
                _gram(record, ci, solver, links, 8)
        self.assertEqual(workers, [1, 2, 4])

    def test_packed_gram(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson
        from third_party.pyscf.density import packed_gram

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        solver.threads = 2
        rng = np.random.default_rng(128)
        for shape in ((1, 1), (511, 53), (131, 80)):
            tile = rng.normal(size=shape)
            np.testing.assert_allclose(packed_gram(solver, tile), tile.T @ tile,
                                       rtol=2e-13, atol=2e-12)

    def test_triangular_workspace(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson
        from third_party.pyscf.density import _gram, _workspace_stride

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        solver.threads = 2
        fn = solver._davidson_library.pyscf_pair_gram_tri
        rng = np.random.default_rng(840)
        ci = rng.normal(size=(128, 128))
        # Same panel width and pair count as the 20o/30e mixed contraction.
        beta = rng.integers(-128, 129, size=(101, 20), dtype=np.int32)
        links = np.empty((4, 16, 3), dtype=np.int32)
        expected = np.zeros((400, 400))
        for tab in links:
            tab[:, 0] = rng.permutation(20)[:16]
            tab[:, 1] = rng.integers(128, size=16)
            tab[:, 2] = rng.choice([-1, 1], size=16)
            panel = np.zeros((101, 400))
            for orbital, src, sign in tab:
                panel[:, 20*orbital:20*(orbital+1)] = (
                    ci[src, abs(beta) - 1] * np.sign(beta) * sign)
            expected += panel.T @ panel

        stride = _workspace_stride(400, 320)
        self.assertEqual(stride, 163400)
        buffer = np.full(2 * stride + 128, -19.)
        allocate = np.empty

        def guarded(shape, *args, **kwargs):
            if shape == (2, stride):
                return buffer[64:-64].reshape(shape)
            return allocate(shape, *args, **kwargs)

        with patch.object(np, "empty", guarded):
            actual = _gram(fn, ci, solver, links, 400, beta=beta)
        self.assertNotEqual(buffer[64], -19.)
        np.testing.assert_array_equal(buffer[:64], -19.)
        np.testing.assert_array_equal(buffer[-64:], -19.)
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12)

    def test_pair_amplitudes(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        solver.threads = 2
        rng = np.random.default_rng(157)
        for n, nelec in ((5, (2, 0)), (5, (0, 3)), (6, (1, 2)), (6, (4, 4)),
                         (6, (5, 4)), (6, (3, 6)), (7, (6, 6)), (10, (5, 5)),
                         (10, (7, 6)), (11, (3, 2))):
            ci = rng.normal(size=tuple(math.comb(n, k) for k in nelec))
            ci *= 1.37 / np.linalg.norm(ci)
            for reorder in (True, False):
                with self.subTest(n=n, nelec=nelec, reorder=reorder):
                    expected = direct_spin1.make_rdm12(ci, n, nelec, reorder=reorder)
                    with patch.object(direct_spin1, "make_rdm12", side_effect=AssertionError):
                        dm1, dm2 = solver.make_rdm12(ci.ravel(), n, nelec, reorder=reorder)
                    for actual, ref in zip((dm1, dm2), expected):
                        np.testing.assert_allclose(actual, ref, atol=2e-12, rtol=2e-12)
                    if reorder:
                        np.testing.assert_allclose(np.einsum("pqrr->pq", dm2),
                                                   (sum(nelec) - 1) * dm1.T, atol=2e-12)
                        maps = solver._density_maps
                        np.testing.assert_allclose(solver.make_rdm1(ci, n, nelec), expected[0],
                                                   rtol=2e-12, atol=2e-12)
                        self.assertIs(solver._rdm1_maps[1], maps[3])
                    else:
                        self.assertIs(maps, solver._density_maps)

    def test_single_amplitudes(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        rng = np.random.default_rng(313)
        for n, nelec in ((5, (0, 1)), (6, (2, 0)), (6, (6, 5)), (6, (4, 3)),
                         (6, (3, 6)), (10, (5, 5)), (11, (7, 8))):
            with self.subTest(n=n, nelec=nelec):
                ci = rng.normal(size=tuple(math.comb(n, k) for k in nelec))
                ci *= 1.37 / np.linalg.norm(ci)
                expected = direct_spin1.make_rdm1(ci, n, nelec)
                with patch.object(direct_spin1, "make_rdm1", side_effect=AssertionError):
                    dm1 = solver.make_rdm1(ci, n, nelec)
                    maps = solver._rdm1_maps
                    scaled = solver.make_rdm1(2 * ci.ravel(), n, nelec)
                self.assertIs(maps, solver._rdm1_maps)
                np.testing.assert_allclose(dm1, expected, atol=2e-12, rtol=2e-12)
                np.testing.assert_allclose(scaled, 4 * expected, atol=2e-12, rtol=2e-12)

    @unittest.skipUnless(library.with_name("libbinsim_casscf.so").is_file(), "Build binsim_casscf")
    def test_orbital_optimization(self):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim
        from third_party.pyscf.response import ParallelResponse

        mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
                    basis="sto-3g", symmetry=False, verbose=0)
        mf = scf.RHF(mol)
        if getattr(mf, "_chkfile", None) is not None:
            self.addCleanup(mf._chkfile.close)
        mf.run()
        ref = mcscf.CASSCF(mf, 4, 6)
        mc = with_binsim(mcscf.CASSCF(mf, 4, 6))
        self.assertIsInstance(mc, ParallelResponse)
        ref.conv_tol = mc.conv_tol = 1e-10
        ref.kernel()
        original_norm = np.linalg.norm
        check = mc._check_ci_step
        transform = mc.ao2mo
        gradients = []
        integrals = []

        def ao2mo(mo):
            if integrals:
                self.assertIsNone(integrals[-1]())
            eris = transform(mo)
            integrals.append(weakref.ref(eris))
            return eris

        def check_step(x, ci1, g, norm_g):
            self.assertAlmostEqual(norm_g, original_norm(g), places=12)
            if gradients:
                self.assertIsNone(gradients[-1]())
            gradients.append(weakref.ref(g))
            return check(x, ci1, g, norm_g)

        def norm(x, *args, **kwargs):
            if gradients:
                self.assertIsNot(x, gradients[-1]())
            return original_norm(x, *args, **kwargs)

        def callback(env):
            if env.get("gci") is not None:
                self.assertAlmostEqual(env["norm_gci"], original_norm(env["gci"]), places=12)

        with patch.object(mc, "_check_ci_step", check_step), patch.object(np.linalg, "norm", norm), \
                patch.object(mc, "ao2mo", ao2mo):
            mc.kernel(callback=callback)
        self.assertTrue(gradients)
        self.assertGreater(len(integrals), 1)
        self.assertIsNone(gradients[-1]())
        self.assertTrue(ref.converged and mc.converged and mc.fcisolver.converged)
        self.assertAlmostEqual(mc.e_tot, ref.e_tot, places=8)
        self.assertEqual(mc.fcisolver.binsim_stats["plan_builds"], 1)
