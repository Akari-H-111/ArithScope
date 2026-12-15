import math
import unittest
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import combinations, product

from arithscope.arith import euler_phi, kernel
from experiments.softmax_spectrum import (
    BalancedApproximation,
    balanced_minimax,
    normalized_extremizer,
    positive_spectrum,
)


def solve(augmented):
    rows = [list(map(Q, row)) for row in augmented]
    for i in range(len(rows)):
        pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if pivot is None:
            return None
        rows[pivot], rows[i] = rows[i], rows[pivot]
        rows[i] = [a / rows[i][i] for a in rows[i]]
        for j, row in enumerate(rows):
            if i != j:
                rows[j] = [a - row[i] * b for a, b in zip(row, rows[i])]
    return [row[-1] for row in rows]


def brute_cube(n, degree, a):
    # All Boolean vertices, unsymmetrized monomials and all choices of active signs.
    subsets = [s for k in range(degree + 1) for s in combinations(range(n), k)]
    rows = [([math.prod(x[i] for i in s) for s in subsets], a ** sum(x)) for x in product((0, 1), repeat=n)]
    variables = len(subsets) + 1
    best = Q(1)
    for active in combinations(rows, variables):
        for signs in product((-1, 1), repeat=variables):
            solution = solve([basis + [sign * f, f] for (basis, f), sign in zip(active, signs)])
            if solution is None or not 0 <= solution[-1] < best:
                continue
            error = solution[-1]
            if all(abs(sum(c * v for c, v in zip(solution[:-1], row)) - f) <= error * f for row, f in rows):
                best = error
    return best


class BalancedTests(unittest.TestCase):
    def test_exact_unsymmetrized_oracle(self):
        for n, d, a in ((2, 0, Q(3, 5)), (2, 1, Q(5, 3)), (3, 1, Q(2)), (3, 2, Q(2))):
            result = balanced_minimax((2, 3, 5)[:n], d, a)
            self.assertEqual(result.error, brute_cube(n, d, a))

    def test_all_classes_and_degrees(self):
        primes = (2, 3, 5, 7)
        for a in (Q(2), Q(4, 5), Q(1)):
            for d in range(len(primes) + 1):
                result = balanced_minimax(primes, d, a)
                self.assertTrue(result.verify())
                self.assertEqual(result.error == 0, d == len(primes) or a == 1)
                coeff = result.ramanujan()
                self.assertEqual(result.width, sum(map(euler_phi, coeff)))
                for t in range(math.prod(primes)):
                    k = sum(t % p == 0 for p in primes)
                    self.assertEqual(sum(v * kernel(m, t) for m, v in coeff.items()), result.evaluate(k))

    def test_tampering_fails(self):
        r = balanced_minimax((2, 3, 5, 7, 11, 13), 3, 2)
        self.assertEqual(r.error, Q(17, 241))
        self.assertFalse(replace(r, dual=r.dual[:-1]).verify())
        self.assertFalse(replace(r, error=Q(0)).verify())
        self.assertFalse(replace(r, coefficients=r.coefficients[::-1]).verify())

    def test_certificate_requires_exact_numbers_and_valid_indices(self):
        near = Q(2**100 + 1, 2**100)
        self.assertFalse(BalancedApproximation((2,), near, (1.0,), Q(), ()).verify())
        integer = BalancedApproximation((2,), 2, (1, 1), 0, ())
        self.assertTrue(integer.verify())
        self.assertIsInstance(integer.ratios()[1], Q)
        self.assertFalse(replace(integer, factor=2.0).verify())
        self.assertFalse(replace(integer, coefficients=(True, 1)).verify())
        self.assertFalse(replace(integer, error=0.0).verify())
        for primes in ((2, 2), (4,), (True,), ([],), (Q(2),)):
            self.assertFalse(replace(integer, primes=primes).verify())
        for dual in (((0, 0.0),), ((False, 0),), ((1,),), ((0, 0), (0, 0)), ((-1, 0),)):
            self.assertFalse(replace(integer, dual=dual).verify())
        # Adjacent integers above binary64 precision remain distinguishable.
        m = 2**100
        near_integer = BalancedApproximation((2,), m + 1, (1, m - 1), 0, ())
        self.assertFalse(near_integer.verify())

    def test_mixed_inputs_preserve_subprecision_gap(self):
        lo = Decimal("1." + "0" * 99 + "1")
        hi = Q(10**100 + 2, 10**100)
        ext = normalized_extremizer({1: lo, 2: hi})
        self.assertEqual((ext.low, ext.high), (1, 2))
        self.assertEqual(ext.error, Decimal("5e-101"))
        self.assertEqual(ext, normalized_extremizer({2: hi, 1: Q(lo)}))

    def test_bound_is_sharp_after_normalization(self):
        ratios = balanced_minimax((2, 3, 5), 1, Q(7, 3)).ratios()
        x = normalized_extremizer(ratios)
        with localcontext() as ctx:
            ctx.prec = 64
            hi, lo = ratios[x.high], ratios[x.low]
            b = Decimal((hi / lo).numerator) / (hi / lo).denominator

            def loss(p):
                return 2 * (p * b / (1 - p + p * b) - p)

            self.assertLess(abs(x.error - loss(x.base_high_probability)), Decimal("1e-60"))
            self.assertGreaterEqual(x.error, max(loss(Decimal(i) / 1000) for i in range(1001)))
            self.assertEqual(x.base_high_probability + x.base_low_probability, 1)
        self.assertEqual(normalized_extremizer({1: 5, 3: 5}).error, 0)

    def test_boundaries(self):
        self.assertTrue(balanced_minimax((), 0, 2).verify())
        for args in [((2, 2), 1, 2), ((6,), 1, 2), ((3,), 2, 2), ((3,), -1, 2), ((3,), 0, 0)]:
            with self.assertRaises(ValueError):
                balanced_minimax(*args)
        with self.assertRaises(TypeError):
            balanced_minimax((2, 3), 1, 1.75)
        for ratios in ({}, {1: 0}, {2: -1}, {0: Decimal("NaN")}):
            with self.assertRaises(ValueError):
                normalized_extremizer(ratios)


class PositiveSpectrumTests(unittest.TestCase):
    def test_against_direct_dft(self):
        rates = {3: Q(1, 3), 4: Q(1, 2), 6: Q(2, 5), 5: 0}
        result = positive_spectrum(rates)
        self.assertEqual(result.period, 12)
        self.assertEqual(result.additive_rank, 6)
        values = [math.exp(sum(r * (kernel(m, t) - 1) for m, r in rates.items())) for t in range(12)]
        for j in range(12):
            order = 12 // math.gcd(j, 12)
            coeff = sum(y * math.cos(math.tau * j * t / 12) for t, y in enumerate(values)) / 12
            self.assertAlmostEqual(coeff, float(result.mass[order]) / euler_phi(order), places=13)
            self.assertGreater(result.mass[order], 0)

    def test_default_bank_positive_approximation(self):
        rates = {m: Q(1, 16) for m in range(1, 17)}
        s = positive_spectrum(rates)
        self.assertEqual((len(s.mass), s.period, s.additive_rank), (240, 720720, 80))
        ratios = s.ratios(tuple(s.mass))
        self.assertLess(max(abs(r - 1) for r in ratios.values()), Decimal("1e-59"))
        approx = s.ratios(tuple(rates))
        self.assertAlmostEqual(float(normalized_extremizer(approx).error), 0.11182916273, places=10)
        with localcontext() as ctx:
            ctx.prec = 64
            gap = sum(v for m, v in s.mass.items() if m not in rates)
            max_error = max(abs(1 - r) * s.target[t] for t, r in approx.items())
            self.assertLess(abs(gap - max_error), Decimal("1e-60"))

    def test_cancellation_fails_closed_and_recovers_at_higher_precision(self):
        with self.assertRaisesRegex(ArithmeticError, "increase precision"):
            positive_spectrum({2: 100}).ratios((1, 2))
        with self.assertRaisesRegex(ArithmeticError, "full reconstruction"):
            positive_spectrum({2: 100}, precision=90).ratios((2, 1))
        ratios = positive_spectrum({2: 100}, precision=180).ratios((1, 2))
        self.assertLess(max(abs(v - 1) for v in ratios.values()), Decimal("1e-90"))

    def test_empty_and_invalid(self):
        self.assertEqual(positive_spectrum({3: 0}).mass, {1: Decimal(1)})
        for rates in ({1: -1}, {0: 1}, {-1: 0}):
            with self.assertRaises(ValueError):
                positive_spectrum(rates)
        s = positive_spectrum({6: 1})
        for orders in ((1, 1), (5,)):
            with self.assertRaises(ValueError):
                s.ratios(orders)
        with self.assertRaises(ArithmeticError):
            positive_spectrum({2: Q(1, 10**80)})


if __name__ == "__main__":
    unittest.main()
