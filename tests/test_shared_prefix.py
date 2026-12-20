from importlib.util import find_spec
import unittest

if find_spec("numpy"):
    import numpy as np
    from experiments.shared_prefix import Moments, dense, group


def forbidden():
    raise AssertionError("accepted group fetched raw prefix")


@unittest.skipUnless(find_spec("numpy"), "needs NumPy")
class SharedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(61008)
        self.k, self.v = self.pairs(113)
        self.q = self.rng.normal(size=(7, 12))
        self.sk, self.sv = self.pairs(9)
        self.db = Moments.build(self.q, self.k, self.v)

    def pairs(self, n):
        return self.rng.normal(size=(n, 12)), self.rng.normal(size=(n, 11))

    def test_all_heads_and_all_ranks(self):
        scale = np.linalg.norm(np.vstack((self.v, self.sv)), axis=1).max()
        for rank in (0, 1, 4, 8, 12):
            index = self.db.compress(rank)
            self.assertEqual(index.size, 16 + 8 * 7 * (2 * 12 + 11 + 5 + rank * (12 + 11 + 1)))
            success = 0
            for magnitude in (0, 1e-6, 0.001, 0.009, 0.05, 0.15, 0.9):
                query = self.q + self.rng.normal(size=self.q.shape) * magnitude
                ref = dense(query, np.vstack((self.k, self.sk)), np.vstack((self.v, self.sv)))
                res = index.attempt(query, self.sk, self.sv, 0.1)
                if res is None:
                    continue
                success += 1
                y, b, n = group(index, query, self.sk, self.sv, 0.1, forbidden)
                self.assertEqual(n, 0)
                self.assertTrue(np.all(b <= 0.1))
                self.assertTrue(np.all(np.linalg.norm(y - ref, axis=1) / scale <= b + 1e-11))
            self.assertGreaterEqual(success, 4)

    def test_one_rejection_forces_one_fetch(self):
        q = self.q.copy()
        q[3] *= 250
        calls = []

        def fetch():
            calls.append(1)
            return self.k, self.v

        y, b, n = group(self.db, q, self.sk, self.sv, 0.01, fetch)
        self.assertEqual(calls, [1])
        self.assertEqual(n, 113)
        np.testing.assert_equal(b, np.zeros(7))
        np.testing.assert_allclose(y, dense(q, np.vstack((self.k, self.sk)), np.vstack((self.v, self.sv))))

    def test_summary_independent_of_original_arrays(self):
        self.assertFalse(np.shares_memory(self.db.a, self.q))
        small = self.db.compress(2)
        self.assertFalse(np.shares_memory(small.axes, self.db.axes))
        ref = dense(self.q, np.vstack((self.k, self.sk)), np.vstack((self.v, self.sv)))
        self.k[:] = np.nan
        self.v[:] = np.nan
        y, _, n = group(small, self.q, self.sk, self.sv, 0.01, forbidden)
        self.assertEqual(n, 0)
        np.testing.assert_allclose(y, ref, atol=1e-12)

    def test_zero_values_and_constant_keys(self):
        q = self.q * 3
        k = np.ones_like(self.k)
        v = np.zeros_like(self.v)
        sk = np.ones_like(self.sk)
        index = Moments.build(self.q, k, v).compress(0)
        y, b, n = group(index, q, sk, self.sv, 0.01, forbidden)
        np.testing.assert_allclose(y, self.sv.sum(axis=0)[None, :].repeat(7, axis=0) / 122, atol=1e-11)
        self.assertEqual(n, 0)
        y, _, _ = group(index, q, sk, np.zeros_like(self.sv), 0.01, forbidden)
        self.assertEqual(np.count_nonzero(y), 0)

    def test_tilt_moves_mass_between_prefix_and_suffix(self):
        k = np.full_like(self.k, 6.0)
        q = np.ones_like(self.q)
        db = Moments.build(np.zeros_like(q), k, self.v)
        actual, _, n = group(db, q, self.sk, self.sv, 0.01, forbidden)
        target = dense(q, np.vstack((k, self.sk)), np.vstack((self.v, self.sv)))
        self.assertEqual(n, 0)
        np.testing.assert_allclose(actual, target, atol=1e-11)

    def test_nested_compression_and_bad_inputs(self):
        db = self.db.compress(9).compress(3)
        self.assertTrue((db.omitted >= self.db.compress(9).omitted).all())
        with self.assertRaises(ValueError):
            db.compress(4)
        with self.assertRaises(ValueError):
            db.attempt(self.q[:4], self.sk, self.sv, 0.01)
        with self.assertRaises(ValueError):
            db.attempt(self.q, self.sk, self.sv, 1.0)
        self.q[0, 0] = np.nan
        with self.assertRaises(ValueError):
            db.attempt(self.q, self.sk, self.sv, 0.01)
