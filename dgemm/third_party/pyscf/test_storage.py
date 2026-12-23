"""Check native HDF5 fallback and the lifetime of PySCF working arrays."""

from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np


build = Path(__file__).resolve().parent / "build-casscf"


@unittest.skipUnless(find_spec("pyscf") and (build / "libpyscf_davidson.so").is_file(),
                     "Build pyscf_davidson and install PySCF")
class Storage(unittest.TestCase):
    def test_davidson_storage(self):
        from pyscf import lib
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        h = np.diag(np.arange(1., 10.))
        h[0, 1] = h[1, 0] = .3
        diag = h.diagonal().copy()
        unit = diag.nbytes / 1e6
        expected = np.linalg.eigvalsh(h)[0]
        paths = []
        files = []
        old_init = lib.misc.H5TmpFile.__init__

        def capture(file, *args, **kwargs):
            old_init(file, *args, **kwargs)
            paths.append(Path(file.filename))
            files.append(weakref.ref(file))

        def run(mode, budget, limit=100):
            solver.davidson_storage = mode
            spaces = []
            log = lib.logger.Logger(StringIO(), lib.logger.INFO)
            with patch.object(lib.misc.H5TmpFile, "__init__", capture):
                e, ci = solver.eig(h.dot, np.ones(9), solver.make_precond(diag),
                                   max_space=8, max_cycle=limit, max_memory=budget * unit,
                                   lindep=1e-20, tol=1e-12, tol_residual=1e-8, verbose=log,
                                   callback=lambda env: spaces.append(env["space"]))
            if limit > 1:
                self.assertAlmostEqual(e, expected, places=10)
                self.assertLess(np.linalg.norm(h @ ci - e * ci), 1e-8)
            return log.stdout.getvalue(), spaces

        log, spaces = run("auto", 10)
        self.assertIn("reducing max_space from 8 to 3", log)
        self.assertEqual(max(spaces), 3)
        self.assertIn("in-core", run("incore", 6, 1)[0])
        with self.assertRaises(MemoryError):
            run("incore", 6)
        with self.assertRaises(ValueError):
            run("invalid", 100)
        self.assertEqual(paths, [])
        for mode, budget in (("auto", 6), ("outcore", 100)):
            log, _ = run(mode, budget)
            self.assertIn("out-of-core HDF5", log)
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(f() is None for f in files))
            self.assertTrue(all(not path.exists() for path in paths))
            paths.clear()
            files.clear()

    def test_reject_ram_storage_before_open(self):
        from pyscf import lib
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson
        from third_party.pyscf.mc1step import _ao2mo
        from third_party.pyscf.storage import check_casscf

        solver = with_parallel_davidson(direct_spin1.FCISolver())
        diag = np.ones(8)
        for fs, driver in (("tmpfs", "sec2"), ("ramfs", "stdio"), ("unknown", None),
                           ("ext4", "core")):
            with patch("third_party.pyscf.storage._filesystem", return_value=fs), \
                    patch.dict(lib.param.H5F_WRITE_KWARGS, driver=driver), \
                    patch.object(lib.misc.H5TmpFile, "__init__", side_effect=AssertionError):
                for mode in ("auto", "outcore"):
                    solver.davidson_storage = mode
                    with self.assertRaisesRegex(RuntimeError, "requires disk storage"):
                        solver.eig(np.negative, diag, solver.make_precond(diag), max_memory=0)
                with self.assertRaisesRegex(RuntimeError, "requires disk storage"):
                    _ao2mo(None, None, None)
                with self.assertRaisesRegex(RuntimeError, "requires disk storage"):
                    check_casscf(SimpleNamespace())

    @unittest.skipUnless(Path("/dev/shm").is_dir(), "Linux shared memory mount")
    def test_shared_memory_path_guards(self):
        from pyscf import lib
        from third_party.pyscf.response import ParallelResponse
        from third_party.pyscf.storage import check_casscf, check_scratch

        # Inspect mount metadata and create only a dangling symlink on disk.
        with TemporaryDirectory() as tmp:
            link = Path(tmp) / "checkpoint"
            link.symlink_to("/dev/shm/pyscf-guard-example.chk")
            mc = SimpleNamespace(chkfile=str(link))
            with self.assertRaisesRegex(RuntimeError, "CASSCF checkpoint"):
                check_casscf(mc)
            with self.assertRaisesRegex(RuntimeError, "CASSCF checkpoint"):
                ParallelResponse.dump_chk(mc, {})
            mc.chkfile = None
            mc._scf = SimpleNamespace(diis_file=str(link))
            with self.assertRaisesRegex(RuntimeError, "SCF requires disk"):
                check_casscf(mc)
        with patch.object(lib.param, "TMPDIR", "/dev/shm"):
            with self.assertRaisesRegex(RuntimeError, "requires disk storage"):
                check_scratch("Davidson")

    def test_ao2mo_storage(self):
        from pyscf import gto, lib, mcscf, scf
        from third_party.pyscf.mc1step import _ao2mo

        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol)
        if getattr(mf, "_chkfile", None) is not None:
            self.addCleanup(mf._chkfile.close)
        mf.run()
        mc = mcscf.CASSCF(mf, 2, 2)
        log = lib.logger.Logger(StringIO(), lib.logger.INFO)
        mc.max_memory = 1
        mol.incore_anyway = True
        memory = _ao2mo(mc, mf.mo_coeff, log)
        self.assertIn("AO2MO in-core", log.stdout.getvalue())
        mol.incore_anyway = False
        disk = _ao2mo(mc, mf.mo_coeff, log)
        self.assertIn("AO2MO out-of-core HDF5", log.stdout.getvalue())
        path = Path(disk.feri.filename)
        self.assertTrue(path.exists())
        np.testing.assert_allclose(disk.ppaa[:], memory.ppaa, atol=1e-12)
        np.testing.assert_allclose(disk.papa[:], memory.papa, atol=1e-12)
        del disk
        self.assertFalse(path.exists())

    @unittest.skipUnless((build / "libbinsim_casscf.so").is_file(), "Build binsim_casscf")
    def test_release_and_rebuild(self):
        from pyscf.fci import direct_spin1, direct_spin1_symm
        from scripts.casscf import with_binsim

        for module in (direct_spin1, direct_spin1_symm):
            mc = SimpleNamespace(mol=None, fcisolver=module.FCISolver())
            solver = with_binsim(mc).fcisolver
            if module is direct_spin1_symm:
                solver.orbsym, solver.wfnsym = [0, 0, 1], 0
            h = np.array([[-2., .2, 0.], [.2, 1., 0.], [0., 0., 3.]])
            eri = np.zeros((6, 6))
            e, x = solver.kernel(h, eri, 3, (1, 1))
            dm = solver.make_rdm1(x, 3, (1, 1))
            solver.make_rdm12(x, 3, (1, 1))
            solver.spin_square(x, 3, (1, 1))
            plan = weakref.ref(solver._plan)
            solver.release_workspace()
            solver.release_workspace()
            self.assertIsNone(plan())
            for key in ("_sector", "_spin_maps", "_density_maps", "_rdm1_maps"):
                self.assertNotIn(key, solver.__dict__)
            self.assertIs(solver.ci, x)
            self.assertEqual(solver.binsim_stats["plan_builds"], 1)
            e1, y = solver.kernel(h, eri, 3, (1, 1), ci0=x)
            self.assertAlmostEqual(e, e1, places=10)
            np.testing.assert_allclose(dm, solver.make_rdm1(y, 3, (1, 1)), atol=1e-10)
            self.assertEqual(solver.binsim_stats["plan_builds"], 2)

    @unittest.skipUnless((build / "libbinsim_casscf.so").is_file(), "Build binsim_casscf")
    def test_parallel_ao2mo_fallback(self):
        from pyscf import gto, mcscf, scf
        from pyscf.mcscf import mc_ao2mo
        from scripts.casscf import with_binsim

        mol = gto.M(atom="Li 0 0 0; H 0 0 1.55", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.kernel()
        mc = with_binsim(mcscf.CASSCF(mf, 3, 2))
        mc.ao2mo_level = 1
        mc.chkfile = None
        with patch.object(mc_ao2mo, "trans_e1_incore", side_effect=AssertionError):
            fast = mc.ao2mo()
        mc.max_memory = 0
        slow = mc.ao2mo()
        self.assertTrue(Path(slow.feri.filename).exists())
        for key in ("vhf_c", "ppaa", "papa", "j_pc", "k_pc"):
            np.testing.assert_allclose(getattr(fast, key), getattr(slow, key)[:], atol=1e-12)
        slow.feri.close()
