"""Compare packed PySCF products with an independent rectangular reference."""

from importlib.util import find_spec
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("pyscf"), "Install PySCF")
class PackedHv(unittest.TestCase):
    def test_sector_products_and_addresses(self):
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from third_party.pyscf import direct_spin1_symm as hv
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver, _Sector

        rng = np.random.default_rng(812)
        solver = FCISolver()
        for labels, nelec, sector in (
                ([0, 1, 2, 4, 0, 1], (3, 2), 7),
                ([0, 1, 3, 7, 0], (0, 2), 3),
                ([0, 1] * 6, (3, 5), 1),
                ([0] * 5, (2, 2), 0),
                ([5] * 5, (2, 1), 5)):
            with self.subTest(labels=labels, nelec=nelec, sector=sector):
                n = len(labels)
                sym = np.array(labels)
                solver.orbsym, solver.wfnsym = sym, sector
                idx = np.concatenate(direct_spin1_symm.sym_allowed_indices(nelec, sym, sector))
                ci = rng.normal(size=idx.size)
                ci /= np.linalg.norm(ci)
                ci.setflags(write=False)
                full = np.zeros(tuple(math.comb(n, k) for k in nelec))
                full.ravel()[idx] = ci
                pairs = (sym[:, None] ^ sym)[np.tril_indices(n)]
                v = rng.normal(size=(pairs.size, pairs.size))
                eri = (v + v.T) * (pairs[:, None] == pairs)
                links = direct_spin1._unpack(n, nelec, None)
                expected = np.asarray(direct_spin1.contract_2e(eri, full, n, nelec)).ravel()[idx]
                addresses = []
                kernel = hv.libfci.FCIcontract_2e_symm1

                def trace(eri_ptr, src, dst, *args):
                    addresses.append((src.value, dst.value))
                    kernel(eri_ptr, src, dst, *args)

                with patch.object(hv.libfci, "FCIcontract_2e_symm1", trace), \
                        patch.object(_Sector, "pack", side_effect=AssertionError("Repacked CI")), \
                        patch.object(_Sector, "unpack", side_effect=AssertionError("Expanded CI")), \
                        patch.object(direct_spin1_symm, "contract_2e", side_effect=AssertionError):
                    for fn, table in ((hv.contract_2e, links), (solver.contract_2e, None),
                                      (solver.contract_2e, links)):
                        actual = fn(eri, ci, n, nelec, table, sym, sector)
                        self.assertEqual(addresses.pop(), (ci.ctypes.data, actual.ctypes.data))
                        self.assertIsInstance(actual, direct_spin1.FCIvector)
                        self.assertFalse(np.shares_memory(actual, ci))
                        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
                    plan = solver._sector.hv_links
                    eri *= -.25
                    actual = solver.contract_2e(eri, ci, n, nelec)
                    self.assertIs(plan, solver._sector.hv_links)
                    np.testing.assert_allclose(actual, -.25 * expected, atol=2e-12, rtol=2e-12)
                np.testing.assert_array_equal(ci, full.ravel()[idx])

    def test_reject_conversions(self):
        from third_party.pyscf import direct_spin1_symm as hv
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver

        solver = FCISolver()
        sym = np.array([0, 0, 1])
        eri = np.eye(6)
        with patch.object(hv.libfci, "FCIcontract_2e_symm1", side_effect=AssertionError):
            for fn in (hv.contract_2e, solver.contract_2e):
                for ci in (np.zeros((3, 3)), np.zeros(9), np.zeros(4), np.zeros(10)[::2],
                           np.ndarray(5, dtype=np.float64, buffer=bytearray(41), offset=1)):
                    with self.assertRaises(ValueError):
                        fn(eri, ci, 3, (1, 1), orbsym=sym)
                with self.assertRaises(TypeError):
                    fn(eri, np.zeros(5, dtype=np.float32), 3, (1, 1), orbsym=sym)
            with self.assertRaises(ValueError):
                hv.contract_2e(eri, np.zeros(1), 3, (1, 1), orbsym=sym, wfnsym=4)
            for target in (None, 0):
                with self.assertRaises(ValueError):
                    solver.kernel(np.eye(3), eri, 3, (1, 1), ci0=np.zeros((3, 3)),
                                  orbsym=sym, wfnsym=target)

    def test_davidson_restart(self):
        from third_party.pyscf.direct_spin1_symm_packed import FCISolver, _Sector

        solver = FCISolver()
        solver.orbsym, solver.wfnsym = [0, 0, 1], 0
        h = np.array([[-2., .2, 0.], [.2, 1., 0.], [0., 0., 3.]])
        eri = np.zeros((6, 6))
        with patch.object(_Sector, "pack", side_effect=AssertionError("Repacked CI")), \
                patch.object(_Sector, "unpack", side_effect=AssertionError("Expanded CI")):
            e, x = solver.kernel(h, eri, 3, (1, 1))
            e1, y = solver.kernel(h, eri, 3, (1, 1), ci0=x)
        self.assertEqual(x.shape, (5,))
        self.assertEqual(y.shape, (5,))
        self.assertAlmostEqual(e, 2 * np.linalg.eigvalsh(h)[0], places=11)
        self.assertAlmostEqual(e, e1, places=11)

    @unittest.skipUnless((Path(__file__).parent / "build/libpyscf_fci.so").is_file(),
                         "Build pyscf_fci")
    def test_c1_rectangular(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.direct_spin1_symm import contract_2e

        ci = np.arange(9.).reshape(3, 3)
        eri = np.eye(6)
        ref = direct_spin1.contract_2e(eri, ci, 3, (1, 1))
        np.testing.assert_allclose(contract_2e(eri, ci, 3, (1, 1), orbsym=None), ref)
