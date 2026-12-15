"""Run python -BS -m unittest research.integer_evidence.test_minimax."""

import json
import unittest
from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from pathlib import Path

from arithscope.arith import kernel
from research.integer_evidence.minimax import CLASSES, ORDERS, exp_negative, normalized_interval, verify


def decimal(x):
    return Decimal(x.numerator) / x.denominator


class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(Path(__file__).with_name("minimax.json").read_text())

    def test_replay(self):
        proof = verify(self.receipt)
        lo, hi = map(Q, proof["normalized_optimum"])
        self.assertLessEqual(hi - lo, Q(1, 10**18))
        self.assertLess(Q(proof["rational_primal_normalized_upper"]) - lo, Q(1, 10**12))
        self.assertGreater(Q(proof["off_support_slack_lower"]), Q(1, 10**5))
        self.assertEqual(len(CLASSES), 240)

    def test_independent_dual_and_rational_primal(self):
        dual = {int(t): v for t, v in self.receipt["dual"].items()}
        proof = self.receipt["proof"]
        self.assertEqual(len(dual), 8)
        for m in ORDERS:
            self.assertEqual(sum(w * kernel(m, t) for t, w in dual.items()), 0)
        with localcontext() as ctx:
            ctx.prec = 75
            coeff = list(map(Q, self.receipt["coefficients"]))
            target = {}
            for t in CLASSES:
                row = [kernel(m, t) for m in ORDERS]
                target[t] = (decimal(sum(row) / len(row)) - 1).exp()
                g = decimal(sum(x * y for x, y in zip(coeff, row, strict=True)))
                self.assertLessEqual(abs(g / target[t] - 1), Decimal(proof["rational_primal_relative_upper"]))
            numerator = sum(w * target[t] for t, w in dual.items())
            denominator = sum(abs(w) * target[t] for t, w in dual.items())
            e = numerator / denominator
            b = ((1 + e) / (1 - e)).sqrt()
            for key, value in [("relative_optimum", e), ("normalized_optimum", 2 * (b - 1) / (b + 1))]:
                lo, hi = map(Decimal, proof[key])
                self.assertLessEqual(lo, value)
                self.assertLessEqual(value, hi)

    def test_series_and_root_endpoints(self):
        with localcontext() as ctx:
            ctx.prec = 75
            for x in [Q(0), Q(1, 10**50), Q(7, 9), Q(1), Q(2)]:
                lo, hi = exp_negative(x)
                self.assertLessEqual(decimal(lo), (-decimal(x)).exp())
                self.assertLessEqual((-decimal(x)).exp(), decimal(hi))
            for e in [Q(0), Q(3, 5), Q(99999, 100000)]:
                lo, hi = normalized_interval(e, e)
                exact = 2 * decimal(e) / (1 + (1 - decimal(e) ** 2).sqrt())
                self.assertLessEqual(decimal(lo), exact)
                self.assertLessEqual(exact, decimal(hi))
        with self.assertRaises(ValueError):
            exp_negative(Q(-1))
        with self.assertRaises(ValueError):
            normalized_interval(Q(0), Q(1))

    def test_tampering(self):
        for section, key, fake in [
            ("spec", "gamma", 2),
            ("proof", "normalized_optimum", ["0", "0"]),
            ("proof", "corrected_orders", []),
            ("dual", "4", 1),
            ("dual", "4", True),
            ("dual", "5", 1),
            ("coefficients", 0, "1/3"),
            ("coefficients", 5, "-1"),
            ("coefficients", 0, "0.01"),
        ]:
            with self.subTest(section=section, key=key, fake=fake):
                receipt = deepcopy(self.receipt)
                receipt[section][key] = fake
                with self.assertRaises(ValueError):
                    verify(receipt)
        receipt = deepcopy(self.receipt)
        receipt["dual"] = {k: -v for k, v in receipt["dual"].items()}
        with self.assertRaisesRegex(ValueError, "dual objective"):
            verify(receipt)


if __name__ == "__main__":
    unittest.main()
