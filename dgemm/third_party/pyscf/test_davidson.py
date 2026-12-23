"""Single-root Davidson, PySCF fallback and both BinSim CI layouts."""

from importlib.util import find_spec
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np


build = Path(__file__).resolve().parent / "build-casscf"


def setUpModule():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")


@unittest.skipUnless(find_spec("pyscf") and (build / "libpyscf_davidson.so").is_file(),
                     "Build pyscf_davidson and install PySCF")
class Davidson(unittest.TestCase):
    def setUp(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        self.solver = direct_spin1.FCISolver()
        self.assertIs(with_parallel_davidson(self.solver), self.solver)

    def test_solver_defaults_and_overrides(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf import davidson

        diag = np.array([-1., 2.])
        guess = np.array([1., 0.])
        precond = self.solver.make_precond(diag)
        self.assertEqual(self.solver.davidson_storage, "incore")
        with self.assertRaises(MemoryError):
            self.solver.eig(np.negative, guess, precond, max_memory=0)
        with patch.object(davidson, "_solve", wraps=davidson._solve) as solve:
            self.solver.eig(np.negative, guess, precond)
            for key, value in dict(max_cycle=9999, max_space=20, tol=1e-10,
                                   tol_residual=1e-7, lindep=1e-18).items():
                self.assertEqual(solve.call_args.kwargs[key], value)

            solver = direct_spin1.FCISolver()
            solver.max_cycle = 75
            solver.max_space = 6
            solver.conv_tol = 1e-11
            solver.conv_tol_residual = 1e-9
            solver.lindep = 1e-20
            davidson.with_parallel_davidson(solver)
            solver.max_cycle = 50
            davidson.with_parallel_davidson(solver)
            solver.eig(np.negative, guess, solver.make_precond(diag), max_space=4)
            self.assertEqual(solver.max_space, 6)
            for key, value in dict(max_cycle=50, max_space=4, tol=1e-11,
                                   tol_residual=1e-9, lindep=1e-20).items():
                self.assertEqual(solve.call_args.kwargs[key], value)

    def test_restart_and_tail(self):
        # The uniform ground state of this periodic chain has energy 0.2.
        # The rank-one term keeps the gap finite as the chain grows.
        n = 8192 + 19
        guess = np.random.default_rng(2026).normal(1., 1., n)
        original = guess.copy()
        steps = []
        calls = 0

        def hop(x):
            nonlocal calls
            calls += 1
            return 3 * x - .4 * (np.roll(x, 1) + np.roll(x, -1)) - 2 * x.mean()

        def record(env):
            self.assertTrue(env["_incore"])
            self.assertEqual(env["icyc"], len(steps))
            for key in ("hv_s", "project_s", "ritz_s", "orth_s", "wall_s"):
                t = env["timings"][key]
                self.assertTrue(np.isfinite(t) and t >= 0)
            steps.append((env["space"], env["e"][0], env["dx_norm"][0]))

        precond = self.solver.make_precond(np.full(n, 3 - 2 / n))
        e, ci = self.solver.eig(hop, lambda: [guess], precond, nroots=1,
                                max_space=4, max_cycle=80, tol=1e-12, tol_residual=1e-8,
                                lindep=1e-20, callback=record)
        self.assertTrue(self.solver.converged)
        self.assertEqual(calls, len(steps))
        self.assertTrue(any(b[0] < a[0] for a, b in zip(steps, steps[1:])))
        self.assertEqual([r[0] for r in steps], [1] + [2 + i % 3 for i in range(calls - 1)])
        np.testing.assert_array_equal(guess, original)
        self.assertAlmostEqual(e, .2, places=11)
        self.assertAlmostEqual(np.linalg.norm(ci), 1., places=11)
        residual = np.linalg.norm(hop(ci) - e * ci)
        self.assertLess(residual, 1e-8)
        self.assertAlmostEqual(steps[-1][1], e, places=12)
        self.assertAlmostEqual(steps[-1][2], residual, places=12)

    def test_restart_reuses_image_and_defers_ritz(self):
        from third_party.pyscf.davidson import _Vectors

        rng = np.random.default_rng(517)
        a = rng.normal(size=(51, 51))
        h = (a + a.T) * .02 + np.diag(np.linspace(-2., 1., len(a)))
        guess = rng.normal(size=len(a))
        images, steps, orth_sizes, writes = [], [], [], []
        inputs = []
        orth, combine = _Vectors.orthogonalize, _Vectors.combine

        def hop(v):
            if len(inputs) == 3:
                self.assertIsNone(inputs[0]())
            inputs.append(weakref.ref(v))
            y = h @ v
            y.flags.writeable = False
            images.append((v.copy(), y))
            return y

        def record_orth(self, xs, *args):
            orth_sizes.append(len(xs))
            return orth(self, xs, *args)

        def record_write(self, xs, *args):
            writes.append(len(images))
            return combine(self, xs, *args)

        def record(env):
            steps.append(env)
            self.assertIn("x0", env)
            if len(steps) in (1, 3, 6):
                keys = iter(env)
                next(keys)
                x = env.get("x0")
                self.assertEqual(len(list(keys)), len(env) - 1)
                self.assertIs(x, env["x0"])
                self.assertFalse(x.flags.writeable)
                self.assertAlmostEqual(x[0] @ h @ x[0], env["e"][0], places=12)
                self.assertAlmostEqual(np.linalg.norm(h @ x[0] - env["e"][0] * x[0]),
                                       env["dx_norm"][0], places=12)

        with patch.object(_Vectors, "orthogonalize", record_orth), \
                patch.object(_Vectors, "combine", record_write):
            e, ci = self.solver.eig(hop, guess, self.solver.make_precond(h.diagonal().copy()),
                                    max_space=3, max_cycle=8, callback=record)
        self.assertFalse(self.solver.converged)
        self.assertEqual(len(images), 8)
        self.assertEqual([s["space"] for s in steps], [1, 2, 3, 2, 3, 2, 3, 2])
        self.assertEqual([s["icyc"] for s in steps if s["restarted"]], [2, 4, 6])
        self.assertEqual(orth_sizes, [1, 2, 1, 2, 1, 2, 1])
        self.assertEqual(writes, [1, 6, 8])
        self.assertAlmostEqual(ci @ h @ ci, e, places=12)
        for x, y in images:
            np.testing.assert_array_equal(y, h @ x)
        for step in steps:
            self.assertNotIn("x0", step)

    def test_small_spaces(self):
        h = np.diag([0., 1., 2., 3.])
        h[0, 1] = h[1, 0] = -.3
        for space in (1, 2):
            steps = []
            e, ci = self.solver.eig(h.dot, np.ones(4), self.solver.make_precond(np.ones(4)),
                                    max_space=space, max_cycle=100, tol=1e-12,
                                    tol_residual=1e-8, lindep=1e-20, callback=steps.append)
            if space == 1:
                self.assertEqual(len(steps), 1)
                self.assertFalse(self.solver.converged)
            else:
                self.assertGreater(len(steps), 3)
                self.assertTrue(self.solver.converged)
                self.assertTrue(all(s["space"] == 2 for s in steps[1:]))
                self.assertLess(np.linalg.norm(h @ ci - e * ci), 1e-8)

    def test_restart_storage_and_alias(self):
        from third_party.pyscf.davidson import _Vectors

        original = _Vectors.restart
        reuse = []

        def record(vectors, xs, ax, coeff, energy, x, hx):
            reuse.append(x is xs[-1])
            return original(vectors, xs, ax, coeff, energy, x, hx)

        diag = np.arange(1., 9.)
        for alias in (False, True):
            calls = []

            def hop(x):
                calls.append(None)
                if alias and len(calls) == 3:
                    calls[-1] = (x.view(), x.copy())
                    return calls[-1][0]
                return diag * x

            with patch.object(_Vectors, "restart", record):
                self.solver.eig(hop, np.ones_like(diag), self.solver.make_precond(np.ones_like(diag)),
                                max_space=3, max_cycle=4)
            if alias:
                np.testing.assert_array_equal(*calls[2])
        self.assertEqual(reuse, [True, False])

    def test_exact_guess_and_cycle_limit(self):
        diag = np.array([-2., 1., 3.])
        for guess, converged in (([-4., 0., 0.], True), ([1., 1., 0.], False)):
            with self.subTest(guess=guess):
                steps = []
                x = np.array(guess)
                e, ci = self.solver.eig(lambda v: diag * v, [x], self.solver.make_precond(diag),
                                        nroots=1, max_cycle=1, callback=steps.append)
                self.assertEqual(self.solver.converged, converged)
                self.assertEqual(len(steps), 1)
                self.assertAlmostEqual(e, np.dot(diag, x**2) / np.dot(x, x))
                self.assertAlmostEqual(abs(np.dot(ci, x)), np.linalg.norm(x))
                np.testing.assert_array_equal(x, guess)

    def test_same_operator_and_guess(self):
        from pyscf.fci import direct_spin1

        rng = np.random.default_rng(101)
        a = rng.normal(size=(127, 127))
        h = (a + a.T) * .025 + np.diag(np.linspace(-1., 2., len(a)))
        h[0, 0] = -2.
        guess = np.eye(1, len(a))[0]
        results = []
        for solver in (direct_spin1.FCISolver(), self.solver):
            solver.level_shift = .02
            precond = solver.make_precond(h.diagonal().copy())
            e, ci = solver.eig(h.dot, [guess], precond, nroots=1, max_space=6,
                               tol=1e-13, tol_residual=1e-9, lindep=1e-22)
            self.assertTrue(solver.converged)
            self.assertLess(np.linalg.norm(h @ ci - e * ci), 1e-9)
            results.append((e, ci))
        (e0, x0), (e1, x1) = results
        self.assertAlmostEqual(e0, e1, places=12)
        self.assertAlmostEqual(abs(x0 @ x1), 1., places=12)

    def test_follow_state(self):
        # Entering the fourth direction abruptly increases the residual.
        diag = np.array([0., 1., 2., -4., 5.])
        off = np.diag([.25, .25, .25, 3.], 1)
        h = np.diag(diag) + off + off.T
        for limit in (4, 5):
            steps = []

            def check(env):
                v = env["x0"][0]
                self.assertAlmostEqual(v @ h @ v, env["e"][0], places=12)
                steps.append((env["space"], env["e"][0]))

            e, ci = self.solver.eig(h.dot, np.eye(5)[0], self.solver.make_precond(diag),
                                    nroots=1, max_space=4, max_cycle=limit, follow_state=True, callback=check)
            self.assertAlmostEqual(ci @ h @ ci, e, places=12)
            if limit == 5:
                self.assertEqual(steps[-1][0], 1)
                self.assertAlmostEqual(steps[-1][1], steps[2][1], places=12)

    def test_native_fallback(self):
        from pyscf.fci import direct_spin1

        h = np.array([[-1., 1.], [1., 1.]])
        with patch.object(direct_spin1.FCISolver, "eig", autospec=True,
                          side_effect=direct_spin1.FCISolver.eig) as native:
            e, _ = self.solver.eig(h.dot, list(np.eye(2)), self.solver.make_precond(h.diagonal().copy()),
                                   nroots=2)
            np.testing.assert_allclose(e, np.linalg.eigvalsh(h))
            native.assert_called_once()
            native.reset_mock()
            e, _ = self.solver.eig(h.dot, [np.array([1., 0.])], lambda dx, *args: dx, nroots=1)
            self.assertAlmostEqual(e, -np.sqrt(2))
            native.assert_called_once()

    def test_c1_guess(self):
        from pyscf import lib
        from pyscf.fci import direct_spin1
        from third_party.pyscf.direct_spin1_symm_packed import C1FCISolver

        solver = lib.set_class(self.solver, (C1FCISolver, type(self.solver)))
        solver.threads = 2
        rng = np.random.default_rng(710)
        for n, nelec, shape in ((1, (1, 1), (1, 1)), (8, (4, 3), (70, 56)),
                                (9, (5, 5), (126, 126))):
            diag = rng.normal(size=shape)
            if shape[0] == 126:
                diag[0, -1] = -100.  # Excluded upper triangle.
                diag[18, 4] = -10.
            expected = direct_spin1.get_init_guess(n, nelec, 1, diag.ravel())[0]
            with patch("pyscf.lib.pack_tril", side_effect=AssertionError), \
                    patch.object(np, "argpartition", side_effect=AssertionError):
                guess, = solver.get_init_guess(n, nelec, 1, diag.ravel())
            np.testing.assert_array_equal(guess, expected)
        # argpartition has no stable tie order. Select the first allowed
        # minimum even when the second one belongs to a different thread.
        diag[90, 5] = -10.
        for threads in (1, 2):
            solver.threads = threads
            tied, = solver.get_init_guess(9, (5, 5), 1, diag.ravel())
            np.testing.assert_array_equal(tied, expected)

    @unittest.skipUnless((build / "libbinsim_casscf.so").is_file(), "Build binsim_casscf")
    def test_c1_driver(self):
        from pyscf.fci import direct_spin1
        from scripts.casscf import with_binsim

        mc = SimpleNamespace(mol=None, fcisolver=direct_spin1.FCISolver())
        solver = with_binsim(mc).fcisolver
        solver.threads = 2
        h = np.array([[-2., .2, 0.], [.2, 1., 0.], [0., 0., 3.]])
        eri = np.zeros((6, 6))
        for nelec in ((1, 1), (1, 0)):
            ref = direct_spin1.FCISolver()
            expected, _ = ref.kernel(h, eri, 3, nelec, ecore=.8)
            with patch.object(direct_spin1, "_unpack", side_effect=AssertionError):
                e, x = solver.kernel(h, eri, 3, nelec, ecore=.8)
                e1, y = solver.kernel(h, eri, 3, nelec, ci0=x, ecore=.8)
            self.assertIsInstance(y, direct_spin1.FCIvector)
            self.assertEqual(y.shape, (3, 3 if nelec[1] else 1))
            self.assertAlmostEqual(e, expected, places=11)
            self.assertAlmostEqual(e1, e, places=11)

    @unittest.skipUnless((build / "libbinsim_casscf.so").is_file(), "Build binsim_casscf")
    def test_binsim_layouts(self):
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from scripts.casscf import with_binsim
        from third_party.pyscf.davidson import ParallelDavidson

        h = np.array([[-2., .2, 0.], [.2, 1., 0.], [0., 0., 3.]])
        eri = np.zeros((6, 6))
        for module, shape in ((direct_spin1, (3, 3)), (direct_spin1_symm, (5,))):
            with self.subTest(layout=shape):
                mc = SimpleNamespace(mol=None, fcisolver=module.FCISolver())
                solver = with_binsim(mc).fcisolver
                self.assertIsInstance(solver, ParallelDavidson)
                if module is direct_spin1_symm:
                    solver.orbsym, solver.wfnsym = [0, 0, 1], 0
                steps = []
                e, ci = solver.kernel(h, eri, 3, (1, 1), ecore=1.5, callback=steps.append)
                self.assertTrue(solver.converged)
                self.assertEqual(ci.shape, shape)
                self.assertAlmostEqual(e, 2 * np.linalg.eigvalsh(h)[0] + 1.5, places=10)
                self.assertEqual(len(steps), solver.binsim_stats["hv_calls"])
                self.assertIn("timings", steps[-1])
