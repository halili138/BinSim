"""Real orbital response, including partial SIMD panels and non-symmetric inputs."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


library = Path(__file__).resolve().parent / "build-casscf/libpyscf_davidson.so"


@unittest.skipUnless(find_spec("pyscf") and library.is_file(), "Build pyscf_davidson and install PySCF")
class OrbitalOps(unittest.TestCase):
    def setUp(self):
        from pyscf.fci import direct_spin1
        from third_party.pyscf.davidson import with_parallel_davidson

        f = with_parallel_davidson(direct_spin1.FCISolver())
        f.threads = 4
        self.mc = SimpleNamespace(ncore=0, max_memory=4000, fcisolver=f)

    def test_blocks(self):
        from third_party.pyscf import orbital_ops as ops

        rng = np.random.default_rng(679)
        for n, c, a in ((5, 0, 3), (17, 4, 12), (39, 7, 9), (36, 1, 32)):
            with self.subTest(n=n, core=c, active=a):
                mc = self.mc
                mc.ncore = c
                rand = rng.standard_normal
                j, k = rand((n, n, a, a)), rand((n, a, n, a))
                eris = SimpleNamespace(ppaa=j, papa=k)
                d, d2, ex = rand((a, a)).T, rand((a,) * 4), rand((a*a, a*a))
                jkc, vhf, hdm = np.empty((c+a, a)), np.empty((n, n)), np.empty_like(k)
                g = ops.gradient(mc, eris, d, d2, ex, jkc, vhf, hdm)
                self.assertIsNot(g, NotImplemented)
                def compare(x, y):
                    np.testing.assert_allclose(x, y, rtol=2e-12, atol=2e-12)
                jtmp = j.reshape(-1, a*a) @ d2.reshape(a*a, -1)
                ktmp = k.transpose(0, 2, 1, 3).reshape(-1, a*a) @ ex
                compare(hdm, (jtmp + ktmp).reshape(j.shape).transpose(0, 2, 1, 3))
                compare(g, np.einsum("puuv->pv", jtmp.reshape(j.shape)[:, c:c+a]))
                compare(vhf, np.einsum("pquv,uv->pq", j, d) - .5*np.einsum("puqv,uv->pq", k, d))
                compare(jkc, np.einsum("ppuv,uv->pu", 6*k.transpose(0, 2, 1, 3)-2*j, d)[:c+a])
                u, r, ddm = rand((n, a)), rand((n, a)), rand((n, n))
                p1, p2 = np.empty((n, a, a*a)), np.empty((n, a*a, a))
                jk, aa11, a11a = ops.response(mc, eris, u, r, ddm, p1, p2)
                compare(jk, np.einsum("pquv,pq->uv", j, ddm) - .5*np.einsum("puqv,pq->uv", k, ddm))
                compare(p1, u.T @ j.reshape(n, n, -1))
                compare(p2, k.transpose(0, 1, 3, 2).reshape(n, -1, n) @ r)
                compare(aa11.reshape(a, -1), u.T @ p1.reshape(n, -1))
                compare(a11a.reshape(a, -1), r.T @ p2.reshape(n, -1))
                total = p1.reshape(n, a, a, a) + p2.reshape(n, a, a, a)
                total += p2.reshape(n, a, a, a).transpose(0, 1, 3, 2)
                compare(ops.keyframe(mc, p1, p2, d2), np.einsum("puwx,wxuv->pv", total, d2))

    def test_low_memory_and_noncontiguous(self):
        from third_party.pyscf import orbital_ops as ops

        mc = self.mc
        x = np.empty((2, 2, 2, 2))
        e = SimpleNamespace(ppaa=x, papa=x)
        m = np.eye(2)
        mc.max_memory = 0
        self.assertIs(ops.gradient(mc, e, m, x, np.eye(4), m, m, x), NotImplemented)
        e.ppaa = x.transpose(2, 3, 0, 1)
        self.assertIs(ops.response(mc, e, m, m, m, x, x), NotImplemented)

    def test_hessian(self):
        from third_party.pyscf.orbital_ops import hessian

        rng = np.random.default_rng(181)
        for n, a in ((11, 1), (9, 8), (40, 13), (86, 12)):
            x = rng.normal(size=(n, a+3))[:, 1:1+a]
            h = rng.normal(size=(n, a, n, a))
            actual = hessian(self.mc, h, x)
            np.testing.assert_allclose(actual, np.einsum("purv,rv->pu", h, x),
                                       atol=2e-12, rtol=2e-12)

    def test_pair_symmetry(self):
        from third_party.pyscf.orbital_ops import gradient

        rng = np.random.default_rng(542)
        for n, c, a in ((16, 3, 11), (42, 10, 20)):
            mc = self.mc
            mc.ncore = c
            j = rng.normal(size=(n, n, a, a))
            j = j + j.transpose(1, 0, 2, 3)
            j = j + j.transpose(0, 1, 3, 2)
            e = SimpleNamespace(ppaa=j, papa=rng.normal(size=(n, a, n, a)))
            d = rng.normal(size=(a, a))
            d2 = rng.normal(size=(a,) * 4)
            ex = rng.normal(size=(a*a, a*a))

            def run(fold):
                e._symmetric_ppaa = fold
                jkc, vhf, h = np.empty((c+a, a)), np.empty((n, n)), np.empty_like(e.papa)
                g = gradient(mc, e, d, d2, ex, jkc, vhf, h)
                return jkc, vhf, h, g

            for ref, actual in zip(run(False), run(True)):
                np.testing.assert_allclose(actual, ref, atol=2e-12, rtol=2e-12)
