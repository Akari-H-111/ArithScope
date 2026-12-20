import math
import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np
    from experiments.certified_tail import Index, decode
    from experiments.phase_candidates import Schedule


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class TailTests(unittest.TestCase):
    def check_query(self, k, v, q, slope, den, index=None):
        n = len(k)
        db = index or Index.build(k)
        seen = []

        def fetch(a, b):
            self.assertTrue(0 <= a < b <= n)
            seen.extend(range(a, b))
            return k[a:b], v[a:b]

        got, stats = decode(db, q, slope, den, fetch)
        self.assertEqual(len(seen), stats["rows"])
        self.assertEqual(len(set(seen)), len(seen))
        z = k.astype(float) @ q.astype(float) / math.sqrt(len(q)) + np.arange(n, dtype=np.float32) * np.float32(slope)
        w = np.exp(z - z.max())
        y = (w / w.sum()) @ v.astype(float)
        scale = np.linalg.norm(v.astype(float), axis=1).max()
        self.assertLessEqual(np.linalg.norm(y - got), scale * (stats["bound"] + 1e-10))
        self.assertLessEqual(stats["bound"], 1 / den)
        self.assertLessEqual(1 - w[seen].sum() / w.sum(), stats["bound"] + 1e-10)
        return stats

    def test_ragged_shapes_and_native_slopes(self):
        rng = np.random.default_rng(571)
        for d, dtype in [(64, np.float32), (128, np.float16)]:
            for n in (1, 15, 16, 17, 47, 48, 49, 91, 263, 2025):
                k = rng.uniform(-2, 2, (n, d)).astype(dtype)
                v = rng.uniform(-1, 1, k.shape).astype(dtype)
                q = rng.uniform(-1, 1, d).astype(dtype)
                for slope in (0.0, 1 / 256, float(np.float32(2**-0.5)), 1.0):
                    self.check_query(k, v, q, slope, 100)

    def test_stream_and_single_extreme(self):
        k = np.zeros((512, 64), np.float32)
        v = k.copy()
        q = np.ones(64, np.float32)
        k[111] = 50
        v[111] = 1000
        db = Index.build(k[:50])
        for chunk in np.array_split(k[50:], 7):
            db = db.extend(chunk)
        self.assertEqual(db.nbytes, 528)
        self.assertEqual(self.check_query(k, v, q, 0.0, 10, db)["rows"], len(k))
        self.assertGreater(self.check_query(k, v, q, 0.5, 10, db)["rows"], len(k) - 111)

    def test_bounded_number_of_fetches(self):
        reads = []
        for n in [1024, 16384, 65536]:
            k = np.zeros((n, 64), np.float32)
            db = Index.build(k)

            def fetch(a, b, limit=n, cache=k):
                self.assertTrue(b <= 16 or a >= limit - 128)
                return cache[a:b], cache[a:b]

            _, meta = decode(db, k[0], 0.125, 100, fetch)
            reads.append(meta["rows"])
        self.assertLessEqual(max(reads) - min(reads), 1)

    def test_invalid_inputs(self):
        k = np.ones((60, 64), np.float16)
        with self.assertRaises(ValueError):
            Index.build(k.astype(float))
        with self.assertRaises(ValueError):
            Index.build(k).extend(np.ones((1, 128), np.float16))
        with self.assertRaises(ValueError):
            decode(Index.build(k), k[0], -0.1, 10, None)
        k[0, 0] = np.nan
        with self.assertRaises(ValueError):
            Index.build(k)

    def test_schedule_prune_fallback_and_ties(self):
        k = np.zeros((256, 128), np.float16)
        k[82, 0] = 64
        k[51, 1] = 48
        v = np.random.default_rng(304).uniform(-1, 1, k.shape).astype(np.float16)
        q = np.zeros((2, 128), np.float16)
        q[:, 0] = 32
        bank = Schedule(k[:64], q, [128, 256], 4, rotated=False)
        q[1] = 0
        q[1, 1] = 32
        with self.assertRaises(ValueError):
            bank.append(k[64:129])
        with self.assertRaises(ValueError):
            bank.query(q, 10, None)
        for n in (128, 256):
            bank.append(k[bank.n : n])
            seen = [[], []]

            def fetch(h, ids, seen=seen):
                seen[h].extend(ids)
                return k[ids], v[ids]

            out = bank.query(q, 100, fetch)
            self.assertLess(out[0][1]["rows"], n)
            self.assertEqual(out[1][1]["rows"], n)
            for h, (y, meta) in enumerate(out):
                z = k[:n].astype(float) @ q[h].astype(float) / np.sqrt(128)
                w = np.exp(z - z.max())
                self.assertEqual(len(seen[h]), len(set(seen[h])))
                self.assertTrue(max(seen[h]) < n)
                self.assertLessEqual(np.linalg.norm(y - (w / w.sum()) @ v[:n]), np.sqrt(128) * meta["bound"] + 1e-10)

    def test_schedule_incremental_cutoff(self):
        rng = np.random.default_rng(621)
        k = rng.normal(size=(123, 128)).astype(np.float16)
        q = rng.normal(size=(7, 128)).astype(np.float16)
        db = Schedule(k[:20], q, [67, 123], 9)
        for a, b in [(20, 23), (23, 67), (67, 120), (120, 123)]:
            db.append(k[a:b])
        for j, n in enumerate((67, 123)):
            x = k[:n].astype(float) - db.center
            scores = x @ db.directions[j].T + 2 * np.linalg.norm(x, axis=1)[:, None]
            for h in range(7):
                self.assertEqual(set(db.ids[j, h]), set(np.argsort(-scores[:, h])[:9]))
                self.assertAlmostEqual(db.ceilings[j, h], np.sort(scores[:, h])[-10], places=10)
