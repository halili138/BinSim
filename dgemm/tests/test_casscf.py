"""Packed CI and BinSim products compared with full-space PySCF."""

from importlib.util import find_spec
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch


library = Path(__file__).resolve().parents[1] / "third_party/pyscf/build-casscf/libbinsim_casscf.so"


def setUpModule():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")


@unittest.skipUnless(find_spec("pyscf"), "Install PySCF")
class PackedCI(unittest.TestCase):
    def test_sector_quantities(self):
        import numpy as np
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver

        rng = np.random.default_rng(2026)
        solver = FCISolver()
        ref = direct_spin1.FCISolver()
        for labels, nelec, sector in (
                ([0, 1] * 5, (4, 4), 0),  # Cross tile boundaries on both spin axes.
                ([0, 0, 1, 1, 2, 2, 3, 3], (3, 3), 0),
                ([0, 1, 2, 3, 4, 5, 1, 0], (3, 2), 3),
                ([0, 1, 2, 4], (1, 2), 7)):
            with self.subTest(labels=labels, nelec=nelec, sector=sector):
                n = len(labels)
                sym = np.asarray(labels)
                solver.orbsym, solver.wfnsym = sym, sector
                h = rng.normal(size=(n, n))
                h = (h + h.T) * (sym[:, None] == sym)
                pairs = (sym[:, None] ^ sym)[np.tril_indices(n)]
                eri = rng.normal(size=(pairs.size, pairs.size))
                eri = (eri + eri.T) * (pairs[:, None] == pairs)
                idx = np.hstack(direct_spin1_symm.sym_allowed_indices(nelec, sym, sector))
                ci = rng.normal(size=idx.size)
                ci /= np.linalg.norm(ci)
                full = np.zeros(tuple(math.comb(n, k) for k in nelec))
                full.ravel()[idx] = ci

                expected = ref.make_hdiag(h, eri, n, nelec).ravel()[idx]
                np.testing.assert_allclose(solver.make_hdiag(h, eri, n, nelec), expected,
                                           atol=1e-12, rtol=1e-12)
                g = ref.absorb_h1e(h, eri, n, nelec, .5)
                expected = np.asarray(ref.contract_2e(g, full, n, nelec)).ravel()[idx]
                actual = solver.contract_2e(g, ci, n, nelec)
                np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-12, rtol=1e-12)
                for name in ("make_rdm1s", "make_rdm1", "spin_square"):
                    actual = getattr(solver, name)(ci, n, nelec)
                    expected = getattr(ref, name)(full, n, nelec)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
                dm1, dm2 = solver.make_rdm12(ci, n, nelec)
                ref1, ref2 = ref.make_rdm12(full, n, nelec)
                np.testing.assert_allclose(dm1, ref1, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(dm2, ref2, atol=1e-12, rtol=1e-12)

    def test_packed_orbital_optimization(self):
        from pyscf import gto, mcscf, scf
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from third_party.pyscf.direct_spin1_symm_packed import with_packed_ci

        mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
                    basis="sto-3g", symmetry="C2v", verbose=0)
        mf = scf.RHF(mol).run()
        ref = mcscf.CASSCF(mf, 4, 4)
        mc = with_packed_ci(mcscf.CASSCF(mf, 4, 4))
        ref.conv_tol = mc.conv_tol = 1e-10
        ref.kernel()
        size = sum(idx.size for idx in ref.fcisolver.sym_allowed_idx)
        self.assertLess(size, ref.ci.size)
        responses = []

        def check_response(env):
            if env.get("gci") is not None:
                responses.append((env["fcivec"].shape, env["gci"].shape))

        mc.callback = check_response
        full_space = AssertionError("Packed CASSCF called a full-space routine")
        with patch.object(direct_spin1, "make_hdiag", side_effect=full_space), \
                patch.object(direct_spin1, "make_rdm12", side_effect=full_space), \
                patch.object(direct_spin1_symm, "sym_allowed_indices", side_effect=full_space):
            mc.kernel()
        self.assertTrue(ref.converged and mc.converged and mc.fcisolver.converged)
        self.assertAlmostEqual(mc.e_tot, ref.e_tot, places=8)
        self.assertTrue(responses)
        for ci_shape, grad_shape in responses:
            self.assertEqual(ci_shape, (size,))
            self.assertEqual(grad_shape, (size,))
        self.assertEqual(mc.ci.shape, (size,))


@unittest.skipUnless(library.is_file() and find_spec("pyscf"), "Build binsim_casscf and install PySCF")
class BinSimCasscf(unittest.TestCase):
    def test_integral_changes(self):
        import numpy as np
        from pyscf.fci import direct_spin1
        from scripts.casscf import BinSimFCI

        solver = BinSimFCI()
        rng = np.random.default_rng(2026)
        n, nelec = 10, (4, 3)
        ci = rng.normal(size=tuple(math.comb(n, k) for k in nelec))
        ci /= np.linalg.norm(ci)
        h = rng.normal(size=(n, n))
        pairs = n * (n + 1) // 2
        v = rng.normal(size=(pairs, pairs))
        g = solver.absorb_h1e(h + h.T, v + v.T, n, nelec, .5)
        # The first operator has no excitations. Later updates mutate the
        # array in place, introduce every excitation type and clear them again.
        buf = np.zeros_like(g)
        for i, value in enumerate((0., g, g.copy(), 0.)):
            buf[:] = value
            vec = np.asfortranarray(ci) if i % 2 else ci.ravel()
            ref = direct_spin1.contract_2e(buf, vec, n, nelec)
            actual = solver.contract_2e(buf, vec, n, nelec)
            np.testing.assert_allclose(np.asarray(actual), np.asarray(ref), atol=1e-12, rtol=1e-12)
        self.assertEqual(solver.binsim_stats, dict(plan_builds=1, integral_updates=3, hv_calls=4))
        for nelec in ((1, 0), (1, 1)):
            actual = solver.contract_2e(np.ones((1, 1)), np.ones(1), 1, nelec)
            self.assertAlmostEqual(actual.item(), sum(nelec)**2)
        self.assertEqual(solver.binsim_stats["plan_builds"], 3)

    def test_symmetry_and_packing(self):
        import numpy as np
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from scripts.casscf import BinSimSymmetryFCI

        solver = BinSimSymmetryFCI()
        n, nelec = 8, (3, 2)
        rng = np.random.default_rng(104)
        labels = np.array([0, 1, 2, 3, 4, 5, 1, 0])
        for sym, sector in ((labels, 3), (labels, 0), (labels[::-1], 0)):
            solver.orbsym, solver.wfnsym = sym, sector
            pairs = (sym[:, None] ^ sym)[np.tril_indices(n)]
            v = rng.normal(size=(pairs.size, pairs.size))
            g = (v + v.T) * (pairs[:, None] == pairs)
            idx = np.hstack(direct_spin1_symm.sym_allowed_indices(nelec, sym, sector))
            ci = np.zeros(tuple(math.comb(n, k) for k in nelec))
            ci.ravel()[idx] = rng.normal(size=idx.size)
            ref = np.asarray(direct_spin1.contract_2e(g, ci, n, nelec))
            for vec, expected in ((ci.ravel()[idx], ref.ravel()[idx]), (ci, ref)):
                actual = solver.contract_2e(g, vec, n, nelec)
                np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-12, rtol=1e-12)
        self.assertEqual(solver.binsim_stats, dict(plan_builds=3, integral_updates=3, hv_calls=6))

    def test_orbital_optimization(self):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim

        mol = gto.M(atom="Li 0 0 0; H 0 0 1.595", basis="sto-3g", symmetry="C2v", verbose=0)
        mf = scf.RHF(mol).run()
        ref = mcscf.CASSCF(mf, 3, 2)
        mc = with_binsim(mcscf.CASSCF(mf, 3, 2))
        ref.conv_tol = mc.conv_tol = 1e-10
        ref.kernel()
        mc.kernel()
        self.assertTrue(ref.converged and mc.converged)
        self.assertAlmostEqual(mc.e_tot, ref.e_tot, places=8)
        self.assertEqual(mc.ci.ndim, 1)
        stats = mc.fcisolver.binsim_stats
        self.assertEqual(stats["plan_builds"], 1)
        self.assertGreater(stats["integral_updates"], 1)
        self.assertGreater(stats["hv_calls"], stats["integral_updates"])
