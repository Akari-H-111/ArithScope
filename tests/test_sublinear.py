import itertools
import random
import unittest
from fractions import Fraction
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np
    from experiments.box_attention import BoxIndex
    from experiments.rank_attention import Locator, RankIndex, RankStream, blocks, dot, rational


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class SublinearTests(unittest.TestCase):
    def test_rank_steps(self):
        for n in [1, 2, 17, 97, 4096, 65536]:
            for d in [2, 3, 10, 100]:
                intervals = list(blocks(n, d))
                self.assertEqual(intervals[0][0], 0)
                self.assertEqual(intervals[-1][1], n)
                for a, b in intervals:
                    self.assertTrue(a + 1 == b or (d - 1) * b <= d * a)
                for left, right in zip(intervals, intervals[1:]):
                    self.assertEqual(left[1], right[0])

    def test_exact_locations_including_degeneracies(self):
        for raw in (
            [[0, 0], [2, 0], [1, 0], [-2, 1], [2, 0], [1, -1]],
            [[1, 2, 3], [0, 0, 0], [2, -1, 1], [1, 1, 1], [3, 1, 1]],
            [[2, 2, 2]] * 5,
        ):
            forms = [tuple(map(rational, x)) for x in raw]
            loc = Locator(forms, 100000)
            for q in itertools.product(range(-2, 3), repeat=len(raw[0])):
                cell, _ = loc.locate(q)
                order = sorted(forms, key=lambda x: dot(loc.witnesses[cell], x))
                self.assertEqual([dot(q, x) for x in order], sorted(dot(q, x) for x in forms))

    def test_integer_overflow_regression(self):
        self.assertIs(type(rational(np.int64(2**62)).numerator), int)
        k = np.array([[2**62, 2**61], [-(2**62), 3], [5, -(2**62)], [1, 2], [0, 0]], np.int64)
        v = np.eye(5)
        tree = RankIndex(k, v, 2)
        for q in ((0, 0), (2**62, -(2**62)), (Fraction(1, 2**62), -1)):
            result, info = tree.query(q)
            scores = [dot(tuple(map(int, x)), q) for x in k]
            w = np.exp([float(x - max(scores)) for x in scores])
            self.assertLessEqual(np.linalg.norm(result - w / w.sum()), info["radius"] + 1e-12)

    def test_rank_reads_and_limits(self):
        n = 4096
        k = np.arange(n)[:, None]
        v = np.sin(k)
        idx = RankIndex(k, v, 10)
        for t in (0.0, 1.0, -1.0, 1e-5, 1e3):
            y, info = idx.query([t])
            w = (t * k).ravel()
            w = np.exp(w - w.max())
            self.assertLessEqual(abs(y[0] - (w @ v[:, 0]) / w.sum()), info["radius"] + 1e-12)
            self.assertLess(info["records"], 100)
        with self.assertRaises(ValueError):
            RankIndex(np.eye(8), np.eye(8), 10, max_cells=4)

    def test_box_ragged_last_page_and_ties(self):
        rng = np.random.default_rng(308)
        for n in (1, 19, 37, 257):
            k = rng.uniform(-5, 5, (n, 128)).astype(np.float16)
            v = rng.uniform(-1, 1, k.shape).astype(np.float16)
            q = rng.uniform(-1, 1, (7, 128)).astype(np.float16)
            q[0] = 0
            for layout in ("input", "norm"):
                idx = BoxIndex(k, v, page=min(n, 16), layout=layout)
                y, s = idx.query(q, 100)
                w = q.astype(float) @ k.astype(float).T / np.sqrt(128)
                w = np.exp(w - w.max(axis=1, keepdims=True))
                target = w @ v.astype(float) / w.sum(axis=1, keepdims=True)
                self.assertLessEqual(
                    np.linalg.norm(y - target, axis=1).max(), 0.01 * np.linalg.norm(v.astype(float), axis=1).max()
                )
                self.assertEqual(s["merged"][0], n)

    def test_no_leaf_fetch(self):
        class Forbidden:
            def __getitem__(self, ids):
                raise AssertionError("unexpected full row fetch")

        k = np.zeros((512, 128), np.float16)
        k[:, 0] = np.repeat([0, 2], 256)
        tree = BoxIndex(k, k)
        tree.keys = tree.values = Forbidden()
        y, s = tree.query(np.ones((1, 128), np.float16))
        self.assertEqual(s["boxes"], 3)
        self.assertEqual(s["keys"] + s["values"], 0)
        self.assertAlmostEqual(y[0, 0], 1.088, delta=0.002)

    def test_append_causal_and_atomic(self):
        stream = RankStream(3, max_cells=128)
        with self.assertRaises(ValueError):
            stream.query([1, 0])
        keys = []
        vals = []
        for i in range(11):
            key = [i % 3, i * i]
            val = [1, (-1) ** i]
            stream.append(key, val)
            keys.append(key)
            vals.append(val)
            self.assertEqual(sum(stream.runs), len(keys))
            self.assertEqual(len(stream.runs), len(keys).bit_count())
            for q in ([0, 0], [-1, 0.05], [1, 1e6]):
                y, r = stream.query(q)
                w = np.asarray(keys) @ q
                w = np.exp(w - w.max())
                self.assertLessEqual(np.linalg.norm(w @ vals / w.sum() - y), 2**0.5 * r["radius"] + 1e-12)
        with self.assertRaises(ValueError):
            stream.append([0], [1, 2])
        stream.limits["max_cells"] = 2
        with self.assertRaises(ValueError):
            stream.append([3, 5], [1, 2])
        self.assertEqual(stream.n, 11)
        stream.raw = None
        self.assertEqual(stream.query([0, 0])[1]["radius"], 0.0)

    def test_weak_order_on_integer_grid(self):
        rng = random.Random(20261216)
        for d, n in [(1, 8), (2, 7), (3, 4), (4, 3)]:
            for _ in range(8):
                keys = [tuple(rational(rng.randrange(-2, 3)) for _ in range(d)) for _ in range(n)]
                tree = Locator(keys, 1000000)
                for q in itertools.product(range(-2, 3), repeat=d):
                    cell, _cuts = tree.locate(q)
                    order = sorted(keys, key=lambda a, witness=tree.witnesses[cell]: dot(a, witness))
                    self.assertEqual([dot(q, a) for a in order], sorted(dot(q, a) for a in keys))
