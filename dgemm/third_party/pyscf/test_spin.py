"""Compare the tiled spin-flip norm with PySCF's full spin operator."""

from importlib.util import find_spec
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class SpinSquare(unittest.TestCase):
    def setUp(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        self.solver = with_parallel_davidson(direct_spin1.FCISolver())
        self.solver.threads = 2

    def test_rectangular_spin_flip(self):
        from pyscf.fci import spin_op
        from third_party.pyscf.spin import spin_square

        rng = np.random.default_rng(9755)
        # Both flip directions, partial packets, multiple tiles and extremal Ms.
        for n, nelec in ((9, (4, 4)), (9, (6, 6)), (10, (5, 4)), (12, (1, 5)),
                         (5, (3, 0)), (6, (3, 6)), (2, (0, 0)), (3, (3, 3))):
            with self.subTest(n=n, nelec=nelec):
                ci = rng.normal(size=tuple(math.comb(n, k) for k in nelec))
                ci *= 1.25 / np.linalg.norm(ci)
                original = ci.copy()
                expected = spin_op.spin_square0(ci, n, nelec)
                actual = spin_square(self.solver, ci.ravel(), n, nelec)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(ci, original)

    def test_spin_eigenstates(self):
        from pyscf.fci import spin_op

        ci = np.array([[0., 1.], [1., 0.]]) / math.sqrt(2)
        with patch.object(spin_op, "spin_square0", side_effect=AssertionError("Unexpected fallback")):
            np.testing.assert_allclose(self.solver.spin_square(ci, 2, 2), (0., 1.), atol=1e-14)
            ci[0, 1] *= -1
            np.testing.assert_allclose(self.solver.spin_square(ci, 2, 2), (2., 3.), atol=1e-14)

    def test_unsupported_inputs(self):
        from third_party.pyscf.spin import spin_square

        ci = np.eye(3)
        for value in (ci.T, ci.astype(complex), ci.ravel()[:2]):
            self.assertIs(spin_square(self.solver, value, 3, (1, 1)), NotImplemented)
