import json
import unittest
from fractions import Fraction as Q
from pathlib import Path

from arithscope.arith import kernel
from experiments.moment_attention import MomentAttention
from experiments.softmax_spectrum import balanced_minimax
from research.integer_evidence.collision import check, report, witness

HERE = Path(__file__).resolve().parents[1] / "research" / "integer_evidence"


class MomentTests(unittest.TestCase):
    def test_certificate_replay_and_mutation(self):
        self.assertEqual(report(), json.loads((HERE / "collision.json").read_text()))
        receipt = json.loads((HERE / "minimax.json").read_text())
        keys = witness(receipt)
        keys[0] = (keys[0][0] + 1, 1)
        with self.assertRaises(ValueError):
            check(receipt, keys)

    def test_fresh_content_and_causal_prefixes(self):
        primes = (2, 3, 5)
        for degree in range(4):
            fit = balanced_minimax(primes, degree, Q(3, 2))
            coeff = fit.ramanujan()
            stream = MomentAttention(coeff, classes=2, relative_bound=fit.error)
            history = []
            for i in range(27):
                t, c, mass, value = (i * 19 % 31) - 16, i % 2, Q(i + 1, 8), Q(i % 5 - 2, 2)
                stream.append(t, value, label=c, mass=mass)
                history.append((t, c, mass, value))
                q = 7 - i
                content = (Q(i + 1, 6), Q(2, i + 1))
                expected = []
                for exact in (False, True):
                    a = b = 0
                    for j, label, w, v in history:
                        f = fit.factor**sum((q - j) % p == 0 for p in primes) if exact else sum(
                            x * kernel(m, q - j) for m, x in coeff.items()
                        )
                        a += f * content[label] * w * v
                        b += f * content[label] * w
                    expected.append(a / b)
                self.assertEqual(stream.read(q, content, shrink=False), expected[0])
                self.assertLessEqual(abs(stream.read(q, content) - expected[1]), fit.error)

    def test_invalid_inputs_do_not_change_state(self):
        with self.assertRaises(ValueError):
            MomentAttention({1: 1, 2: 2})
        stream = MomentAttention({1: 1})
        saved = stream.snapshot()
        for kwargs in ({"mass": -1}, {"label": 1}, {"mass": 1.0}):
            with self.assertRaises(ValueError):
                stream.append(0, 0, **kwargs)
        with self.assertRaises(ValueError):
            stream.append(0, 2)
        with self.assertRaises(ValueError):
            stream.read(0)
        self.assertEqual(saved, stream.snapshot())
