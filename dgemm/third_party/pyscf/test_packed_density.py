"""Check packed spin and density kernels against PySCF's rectangular reference."""

from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class PackedDensity(unittest.TestCase):
    def setUp(self):
        from third_party.pyscf.davidson import with_parallel_davidson
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver

        self.solver = with_parallel_davidson(FCISolver())
        self.solver.threads = 3

    def test_sectors(self):
        from pyscf.fci import direct_spin1, spin_op

        solver = self.solver
        rng = np.random.default_rng(813)
        # Include disjoint alpha/beta source irreps, extremal Ms, both
        # spin-flip directions, partial panels and multiple beta tiles.
        for labels, nelec in (
                ([0, 1, 3, 7, 0], (0, 3)),
                ([0, 1, 3, 7, 0], (3, 5)),
                ([0, 1, 2, 4, 0, 1], (1, 2)),
                ([1, 1, 3, 0, 7, 2, 4], (5, 5)),
                (list(range(8)) + [0, 1, 5], (6, 5)),
                ([0, 1] * 5, (5, 5)),
                ([0] * 12, (2, 5))):
            with self.subTest(labels=labels, nelec=nelec):
                n = len(labels)
                solver.orbsym = labels
                solver.wfnsym = int(np.bitwise_xor.reduce(labels[:nelec[0]] + labels[-nelec[1]:]))
                space = solver._space(n, nelec)
                ci = rng.normal(size=space.size)
                ci *= 1.25 / np.linalg.norm(ci)
                original = ci.copy()
                full = space.unpack(ci, (len(space.alpha.strings), len(space.beta.strings)))
                ref_spin = spin_op.spin_square0(full, n, nelec)
                ref_dm = direct_spin1.make_rdm1s(full, n, nelec)
                with patch.object(space, "intermediates", side_effect=AssertionError("Fallback")), \
                        patch.object(space, "unpack", side_effect=AssertionError("Expanded CI")):
                    np.testing.assert_allclose(solver.spin_square(ci, n, nelec), ref_spin, atol=2e-12)
                    np.testing.assert_allclose(solver.make_rdm1s(ci, n, nelec), ref_dm, atol=2e-12)
                    links = space.packed_density_links
                    for reorder in (False, True):
                        expected = direct_spin1.make_rdm12(full, n, nelec, reorder=reorder)
                        result = solver.make_rdm12(ci, n, nelec, reorder=reorder)
                        for actual, ref in zip(result, expected):
                            np.testing.assert_allclose(actual, ref, rtol=2e-12, atol=2e-12)
                    self.assertIs(space.packed_density_links, links)
                    np.testing.assert_array_equal(original, ci)

    def test_reuse_and_fallback(self):
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver

        solver = self.solver
        solver.orbsym, solver.wfnsym = [0, 1, 1, 2, 3, 4], 1
        args = (6, (3, 3))
        space = solver._space(*args)
        ci = np.random.default_rng(923).normal(size=space.size)
        ci /= np.linalg.norm(ci)
        x = np.repeat(ci, 2)[::2]
        self.assertFalse(x.flags.c_contiguous)
        fallback = FCISolver()
        fallback.orbsym, fallback.wfnsym = solver.orbsym, solver.wfnsym
        for method in ("make_rdm12", "spin_square"):
            ref = getattr(fallback, method)(ci, *args)
            for value in (ci, x):
                actual = getattr(solver, method)(value, *args)
                for a, b in zip(actual, ref):
                    np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)
        links = space.packed_spin_links
        spin = solver.spin_square(ci, *args)[0]
        ci *= 2
        self.assertAlmostEqual(solver.spin_square(ci, *args)[0], 4 * spin, places=12)
        self.assertIs(links, space.packed_spin_links)
        solver.release_workspace()
        self.assertIsNone(solver._sector)
