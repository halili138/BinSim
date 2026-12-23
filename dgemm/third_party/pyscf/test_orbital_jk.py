"""Check the s8 orbital JK contractions against PySCF and full AO integrals."""

import ctypes as ct
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class OrbitalJK(unittest.TestCase):
    def setUp(self):
        from pyscf import gto
        from pyscf.scf import hf
        from third_party.pyscf.orbital_jk import get_jk

        self.get_jk = get_jk
        self.rng = np.random.default_rng(280)
        self.mf = hf.RHF(gto.M(verbose=0))
        solver = SimpleNamespace(threads=3, _davidson_library=ct.CDLL(str(library)))
        self.mc = SimpleNamespace(_scf=self.mf, fcisolver=solver, max_memory=1e9)

    def fixture(self, n):
        pairs = n * (n + 1) // 2
        self.mf._eri = self.rng.normal(size=pairs * (pairs + 1) // 2)
        x = self.rng.normal(size=(2, n, n))
        return x + x.transpose(0, 2, 1)

    def check(self, dm, expected):
        original = np.asarray(dm).copy()
        actual = self.get_jk(self.mc, self.mf.mol, dm)
        self.assertIsNot(actual, NotImplemented)
        np.testing.assert_array_equal(original, dm)
        for out, ref in zip(actual, expected):
            self.assertEqual(out.shape, original.shape)
            np.testing.assert_array_equal(out, out.swapaxes(-2, -1))
            np.testing.assert_allclose(out, ref, rtol=2e-12, atol=2e-12)

    def test_repeated_indices(self):
        from pyscf import ao2mo

        n = 3
        dm = self.fixture(n)
        for p in range(self.mf._eri.size):
            self.mf._eri.fill(0.)
            self.mf._eri[p] = 1.
            eri = ao2mo.restore(1, self.mf._eri, n)
            self.check(dm, (np.einsum("ijkl,xkl->xij", eri, dm),
                            np.einsum("ijkl,xjk->xil", eri, dm)))

    def test_single_and_batch(self):
        for n in (1, 8, 17, 43):
            dm = self.fixture(n)
            for x in (dm[0].T, dm[:1], tuple(dm)):
                expected = self.mf.get_jk(self.mf.mol, x)
                for threads in (1, 3):
                    with self.subTest(n=n, threads=threads, shape=np.shape(x)):
                        self.mc.fcisolver.threads = threads
                        self.check(x, expected)

    def test_rotated_density(self):
        core = self.fixture(19)[0]
        cu = np.linalg.qr(self.rng.normal(size=(19, 9)))[0]
        casdm = self.rng.normal(size=(9, 9))
        active = cu @ (casdm + casdm.T) @ cu.T
        active[0, 1] = np.nextafter(active[1, 0], np.inf)
        self.assertFalse(np.array_equal(active, active.T))
        self.check((core, active), self.mf.get_jk(self.mf.mol, (core, active)))

    def test_memory_budget(self):
        from pyscf import lib

        n = 43
        dm = self.fixture(n)
        expected = self.mf.get_jk(self.mf.mol, dm)
        allocate, workers = np.empty, []
        stride = 2 * (n * (n + 1) // 2 + n * n)

        def record(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape[-1] == stride:
                workers.append(shape[0])
            return allocate(shape, *args, **kwargs)

        with patch.object(lib, "current_memory", return_value=(10., 0.)), patch.object(np, "empty", record):
            for mb in (10., 10.16, 11.):
                self.mc.max_memory = mb
                self.check(dm, expected)
        self.assertEqual(workers, [1, 2, 3])

    def test_fallback(self):
        dm = self.fixture(5)
        mol = self.mf.mol
        for kwargs in (dict(hermi=0), dict(hermi=2), dict(with_j=False), dict(with_k=False),
                       dict(omega=.1)):
            self.assertIs(self.get_jk(self.mc, mol, dm, **kwargs), NotImplemented)
        for x in (dm.astype(complex), dm.astype(np.float32), dm[:, :-1], dm[:0], dm[[0, 1, 0]]):
            self.assertIs(self.get_jk(self.mc, mol, x), NotImplemented)
        eri = self.mf._eri
        for other in (None, eri[:-1], eri[::-1], eri.astype(np.float32), np.zeros((15, 15))):
            with patch.object(self.mf, "_eri", other):
                self.assertIs(self.get_jk(self.mc, mol, dm), NotImplemented)
        with patch.object(self.mf, "get_jk"):
            self.assertIs(self.get_jk(self.mc, mol, dm), NotImplemented)
        self.assertIs(self.get_jk(self.mc, object(), dm), NotImplemented)
        self.mc.fcisolver._davidson_library = None
        self.assertIs(self.get_jk(self.mc, mol, dm), NotImplemented)

    def test_workspace_lifetime(self):
        from pyscf import gto, mcscf, scf
        from scripts.casscf import with_binsim
        import weakref

        if not library.with_name("libbinsim_casscf.so").is_file():
            self.skipTest("Build binsim_casscf")
        mol = gto.M(atom="Li 0 0 0; H 0 0 1.60", basis="6-31g", verbose=0)
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.kernel()
        mc = with_binsim(mcscf.CASSCF(mf, 3, 2))
        mc.max_cycle_macro = 1
        mc.chkfile = None
        jk = mc.update_jk_in_ah
        refs = []

        def check(*args):
            result = jk(*args)
            current = mc._orbital_jk_work
            if refs:
                self.assertIs(refs[-1](), current)
            refs.append(weakref.ref(current))
            return result

        with patch.object(mc, "update_jk_in_ah", check):
            mc.kernel()
        self.assertGreater(len(refs), 1)
        self.assertIsNone(refs[-1]())
        self.assertNotIn("_orbital_jk_work", mc.__dict__)

    def test_reuse_with_limited_threads(self):
        from pyscf import lib

        dm = self.fixture(43)
        self.mc._orbital_jk_work = None
        self.mc.max_memory = 10.16
        with patch.object(lib, "current_memory", return_value=(10., 0.)) as memory:
            self.get_jk(self.mc, self.mf.mol, dm)
            original = self.mc._orbital_jk_work
            self.assertEqual(original.shape[0], 2)
            memory.return_value = (10. + original.nbytes / 1e6, 0.)
            self.get_jk(self.mc, self.mf.mol, dm)
            self.assertIs(original, self.mc._orbital_jk_work)
