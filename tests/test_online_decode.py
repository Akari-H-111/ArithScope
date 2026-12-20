import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np
    from experiments.online_decode import verify_attention, Continuations, accept, Rolling


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class OnlineTests(unittest.TestCase):
    def test_fold_matches_dense_and_reads_once(self):
        rng = np.random.default_rng(603)
        for n, b, page in [(0, 1, 16), (1, 5, 16), (31, 3, 15), (257, 16, 64)]:
            q = rng.normal(size=(7, b, 12))
            k = rng.normal(size=(n + b, 12))
            v = rng.normal(size=(n + b, 9))
            if n:
                k[0] *= 1000
            seen = []

            def fetch(a, z, k=k, v=v, seen=seen):
                seen.extend(range(a, z))
                return k[a:z], v[a:z]

            result = verify_attention(q, k[n:], v[n:], n, fetch, page)
            self.assertEqual(seen, list(range(n)))
            for i in range(b):
                scores = q[:, i] @ k[: n + i + 1].T / np.sqrt(12)
                w = np.exp(scores - scores.max(1, keepdims=True))
                np.testing.assert_allclose(result[:, i], w @ v[: n + i + 1] / w.sum(1, keepdims=True), atol=1e-11)

    def test_draft_never_sees_rejected_tokens(self):
        index = Continuations([4, 5, 6, 4, 5])
        self.assertEqual(index.draft(5), [6, 4, 5, 6, 4])
        self.assertEqual(accept([6, 4, 5], [6, 7, 9, 0]), [6, 7])
        self.assertEqual(accept([6, 4, 5], [6, 4, 5, 9]), [6, 4, 5, 9])
        self.assertEqual(accept([6, 4], [6, 4, 5], {4}), [6, 4])
        for token in [6, 7]:
            index.push(token)
        self.assertEqual(index.draft(5), [])
        self.assertEqual(accept([], [0]), [0])

    def test_rolling_matches_stream_and_never_grows(self):
        n = 2048
        k = np.random.default_rng(308).normal(size=(2, 3, 2, n, 4)).astype(np.float16)
        bank = Rolling((2, 3, 2, 4), n, 22)
        other = Rolling((2, 3, 2, 4), n, 22)
        other.load(k[..., :1251, :])
        for i in range(n):
            bank.push(k[..., i, :])
            if i >= 1251:
                other.push(k[..., i, :])
        self.assertEqual(bank.n, n)
        self.assertEqual(bank.size, 16 + 6 * 46)
        self.assertEqual(bank.data.nbytes, bank.size * 2 * 3 * 2 * 4 * 2)
        np.testing.assert_equal(bank.data, other.data)
        with self.assertRaises(ValueError):
            bank.push(k[..., 0, :])

    def test_sample_membership(self):
        n = 1024
        data = np.broadcast_to(np.arange(n, dtype=np.float16)[None, None, None, :, None], (1, 1, 2, n, 1))
        hits = np.zeros(n)
        for seed in range(300):
            bank = Rolling((1, 1, 2, 1), n, seed)
            bank.load(data)
            ids = bank.data[0, 0, 0, :, 0].astype(int)
            self.assertEqual(len(set(ids)), bank.size)
            hits[ids] += 1
        self.assertEqual(hits[:16].min(), 300)
        self.assertEqual(hits[-64:].min(), 300)
        self.assertAlmostEqual(hits[16:-64].mean(), 300 * 128 / 944)
        self.assertLess(hits[16:-64].std(), 9.0)

    def test_constant_scores_include_multiplicity(self):
        n = 1024
        bank = Rolling((1, 1, 2, 1), n, 11)
        x = np.zeros((1, 1, 2, n, 1), dtype=np.float16)
        x[:, :, 1, 16:-64] = 1
        bank.load(x)
        y = bank.read(0, np.ones((7, 1, 1)), np.zeros((1, 2, 1, 1)))
        np.testing.assert_allclose(y, 944 / 1025)

    def test_hidden_spike_can_break_a_sparse_draft(self):
        n = 1024
        bank = Rolling((1, 1, 2, 1), n, 11)
        x = np.zeros((1, 1, 2, n, 1), dtype=np.float16)
        x[:, :, 1, :, 0] = np.arange(n)
        bank.load(x)
        missing = next(i for i in range(n) if i not in bank.data[0, 0, 1, :, 0])
        x.fill(0.0)
        x[0, 0, :, missing, 0] = [40.0, 1.0]
        bank = Rolling((1, 1, 2, 1), n, 11)
        bank.load(x)
        y = bank.read(0, np.ones((7, 1, 1)), np.zeros((1, 2, 1, 1)))
        self.assertEqual(y.max(), 0)
        self.assertGreater(np.exp(40) / (n + np.exp(40)), 0.999)
