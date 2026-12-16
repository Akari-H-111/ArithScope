import math
import unittest
from decimal import Decimal, localcontext
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np

    from experiments.omit_kv import GRID, LIMIT, SCALE, attend, endpoints, exp_tables, norm_codes, pack, recover, scores


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class OmissionTests(unittest.TestCase):
    def test_planes_and_enclosures(self):
        x = np.arange(65536, dtype=np.uint16).view(np.float16)
        k = x[np.isfinite(x) & (np.abs(x) <= 512)]
        k = np.resize(k, (math.ceil(len(k) / 128), 128))
        for bits in (8, 12):
            a, b = pack(k, bits)
            self.assertEqual(a.nbytes + b.nbytes, k.nbytes)
            self.assertEqual(recover(a, b).tobytes(), k.tobytes())
            lo, hi = endpoints(a)
            self.assertTrue(np.all((lo <= k) & (k <= hi)))

    def test_skip_forbidden_access(self):
        keys = np.zeros((50, 128), np.float16)
        keys[0, 0], keys[1, 0] = 512, -512
        q = np.zeros((2, 128), np.float16)
        q[:, 0] = [128, -128]
        v = np.ones_like(keys)
        v[1] *= -1
        for bits in (8, 12):
            a, b = pack(keys, bits)
            called = []

            def fetch(x, ids, called=called):
                self.assertEqual(ids.tolist(), [0, 1])
                called.append(True)
                return x[ids]

            d = attend(q, a, lambda ids, b=b, fetch=fetch: fetch(b, ids), lambda ids, fetch=fetch: fetch(v, ids), 100)
            self.assertEqual(len(called), 2)
            np.testing.assert_allclose(d.output, v[:2].astype(float), rtol=0, atol=1e-8)

    def test_all_zero_and_tie(self):
        k = np.zeros((200, 128), np.float16)
        v = np.ones_like(k)
        p, s = pack(k, 12)
        out = attend(k[:1], p, s.__getitem__, v.__getitem__, 10)
        self.assertLess(len(out.keys), len(k))
        self.assertLessEqual(abs(out.output[0, 0] - 1), 0.1)
        codes, cap = norm_codes(k)
        self.assertEqual(cap, 0)
        result = attend(k[:1], p, s.__getitem__, k.__getitem__, 10, codes)
        self.assertEqual(len(result.values), 0)
        self.assertTrue((result.output == 0).all())

    def test_exact_norm_codes(self):
        v = np.array([[0] * 128, [65504] * 128, [2**-24] * 128, [256, 2**-24] * 64], dtype=np.float16)
        c, cap = norm_codes(v)
        for code, row in zip(c, v):
            exact = sum(int(float(x) * 2**24) ** 2 for x in row)
            self.assertLessEqual(exact * 255**2, int(code) ** 2 * cap)
            if code:
                self.assertGreater(exact * 255**2, (int(code) - 1) ** 2 * cap)

    def test_table_and_fixed_point_dots(self):
        rng = np.random.default_rng(239)
        q = rng.uniform(-128, 128, (6, 128)).astype(np.float16)
        k = rng.uniform(-512, 512, (10, 128)).astype(np.float16)
        q[:2] = np.array([128, -128])[:, None]
        k[:2] = np.array([512, -512])[:, None]
        lo, hi = scores(q, k, k)
        a, b = exp_tables()
        with localcontext() as ctx:
            ctx.prec = 65
            for i, x in enumerate(q):
                for j, y in enumerate(k):
                    dot = sum(int(float(u) * 2**24) * int(float(w) * 2**24) for u, w in zip(x, y))
                    real = Decimal(dot) * GRID / 2**48 / Decimal(128).sqrt()
                    self.assertLessEqual(int(lo[i, j]), real)
                    self.assertLessEqual(real, int(hi[i, j]))
            for i in [0, 1, GRID, 2 * GRID, LIMIT - 1, LIMIT, LIMIT + 9999]:
                mass = (-Decimal(i) / GRID).exp() * SCALE
                self.assertLessEqual(int(a[min(i, LIMIT)]), mass)
                self.assertLessEqual(mass, int(b[min(i, LIMIT)]))

    def test_bad_inputs(self):
        k = np.zeros((2, 128), np.float16)
        for issue in (np.inf, np.nan, 513):
            with self.assertRaises(ValueError):
                pack(k + np.float16(issue), 12)
        a, b = pack(k, 8)
        with self.assertRaises(ValueError):
            attend(k + 129, a, b.__getitem__, k.__getitem__, 100)
