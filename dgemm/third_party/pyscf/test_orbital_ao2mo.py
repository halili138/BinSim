"""Check the packed AO transformation against PySCF and dense contraction."""

import ctypes as ct
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class OrbitalAO2MO(unittest.TestCase):
    def setUp(self):
        from third_party.pyscf.orbital_ao2mo import ao2mo

        self.transform = ao2mo
        self.solver = SimpleNamespace(threads=3, _davidson_library=ct.CDLL(str(library)))

    def fixture(self, n, m, nc, na, s8):
        rng = np.random.default_rng(361)
        mo = np.linalg.qr(rng.normal(size=(n, m)))[0]
        if s8:
            mo = np.asfortranarray(mo)
        pairs = n * (n + 1) // 2
        # Intentionally omit pair-exchange symmetry for s4.
        eri = rng.normal(size=pairs * (pairs + 1) // 2 if s8 else (pairs, pairs))
        jk = Mock(return_value=(rng.normal(size=(n, n)), rng.normal(size=(n, n))))
        mf = SimpleNamespace(_eri=eri, get_jk=jk)
        return SimpleNamespace(mol=SimpleNamespace(incore_anyway=False), _scf=mf, get_jk=jk,
                               mo_coeff=mo, ncore=nc, ncas=na, fcisolver=self.solver,
                               max_memory=1e9)

    def test_incore(self):
        from pyscf.mcscf.mc_ao2mo import _ERIS

        for shape in ((19, 17, 3, 9, True), (17, 14, 3, 11, False), (7, 5, 1, 3, True)):
            with self.subTest(shape=shape):
                mc = self.fixture(*shape)
                expected = _ERIS(mc, mc.mo_coeff)
                mc.get_jk.reset_mock()
                original = mc._scf._eri.copy()
                actual = self.transform(mc, mc.mo_coeff)
                self.assertIsInstance(actual, _ERIS)
                mc.get_jk.assert_called_once()
                np.testing.assert_array_equal(original, mc._scf._eri)
                mc.fcisolver.threads = 1
                single = self.transform(mc)
                mc.fcisolver.threads = 3
                for name in ("vhf_c", "ppaa", "papa", "j_pc", "k_pc"):
                    array = getattr(actual, name)
                    self.assertTrue(array.flags.c_contiguous)
                    np.testing.assert_allclose(array, getattr(expected, name), atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(array, getattr(single, name))

    def test_no_core(self):
        from pyscf import ao2mo

        mc = self.fixture(10, 10, 0, 10, True)
        out = self.transform(mc)
        eri = ao2mo.restore(1, mc._scf._eri, 10)
        dense = np.einsum("ijkl,ip,jq,kr,ls->pqrs", eri, *([mc.mo_coeff] * 4), optimize=True)
        np.testing.assert_allclose(out.ppaa, dense, atol=1e-12)
        np.testing.assert_allclose(out.papa, dense, atol=1e-12)
        self.assertEqual(out.j_pc.shape, (10, 0))
        self.assertEqual(out.k_pc.shape, (10, 0))

    def test_fallback(self):
        mc = self.fixture(19, 17, 3, 9, True)
        for eri in (None, mc._scf._eri[::2], np.empty(10), mc._scf._eri.astype(np.float32)):
            with patch.object(mc._scf, "_eri", eri):
                self.assertIs(self.transform(mc), NotImplemented)
        self.assertIs(self.transform(mc, mc.mo_coeff.astype(complex)), NotImplemented)
        mc.max_memory = 0
        self.assertIs(self.transform(mc), NotImplemented)
        mc.get_jk.assert_not_called()
        mc.mol.incore_anyway = True
        self.assertIsNot(self.transform(mc), NotImplemented)
