import unittest
from collections import Counter
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations, product
from math import gcd, lcm
from random import Random

from arithscope.arith import ramanujan_sum_closed
from experiments.integer_basis import compile_basis


def _closure(orders):
    return tuple(sorted({d for m in orders for d in range(1, m + 1) if m % d == 0}))


def _phi(m):
    return sum(gcd(x, m) == 1 for x in range(m))


def _read(row, state):
    return sum(w * state[i] for i, w in row)


class IntegerBasisTests(unittest.TestCase):
    def test_each_residue_pair(self):
        for mode in ("mixed", "path"):
            for m in range(1, 49):
                orders = (m,) if mode == "path" else _closure([m])
                basis = compile_basis(orders, mode=mode)
                states = [dict(basis.encode(k)) for k in range(m)]
                expected = [ramanujan_sum_closed(m, r) for r in range(m)]
                for q in range(m):
                    row = basis.decode(m, q)
                    self.assertEqual(
                        [sum(w * state.get(i, 0) for i, w in row) for state in states],
                        [expected[(q - k) % m] for k in range(m)],
                    )

    def test_all_divisor_closed_banks_through_twelve(self):
        checked = 0
        for size in range(1, 13):
            for orders in combinations(range(1, 13), size):
                if orders != _closure(orders):
                    continue
                basis = compile_basis(orders)
                keys = [dict(basis.encode(k)) for k in range(basis.width)]
                for m in orders:
                    expected = [ramanujan_sum_closed(m, x) for x in range(m)]
                    for q in range(m):
                        hist = basis.histogram(m, q)
                        read = basis.decode(m, q)
                        for k, key in enumerate(keys):
                            self.assertEqual(sum(w * key.get(i, 0) for i, w in hist), int(k % m == q))
                            self.assertEqual(sum(w * key.get(i, 0) for i, w in read), expected[(q - k) % m])
                checked += 1
        self.assertEqual(checked, 252)

    def test_signed_positions_repeated_keys_and_non_nested_banks(self):
        rng = Random(214)
        top = 2**62 - 1
        keys = [top, -top, -top, 0, 0] + [rng.randrange(-top, top) for _ in range(53)]
        banks = [(16, 15, 12, 49, 72), (27, 50), (42, 63, 84)] + [rng.sample(range(1, 40), 6) for _ in range(8)]
        for maxima in banks:
            orders = _closure(maxima)[::-1]
            basis = compile_basis(orders)
            self.assertEqual(basis.mode, "mixed")
            self.assertEqual(basis.orders, orders)
            self.assertEqual(basis.width, sum(map(_phi, orders)))
            state = [0] * basis.width
            for k in keys:
                for i, w in basis.encode(k):
                    state[i] += w
            self.assertEqual(state, [sum(k % m == r for k in keys) for m, r in basis.slots])
            for m in orders:
                truth = Counter(k % m for k in keys)
                for r in range(m):
                    row = basis.histogram(m, r - m)
                    self.assertEqual(_read(row, state), truth[r])
                for q in (top, -top, -3, 0):
                    want = sum(ramanujan_sum_closed(m, q - k) for k in keys)
                    self.assertEqual(_read(basis.decode(m, q), state), want)

    def test_path_crt_tensor_support_and_signed_pairing(self):
        orders = (210, 1, 360, 35, 8)
        basis = compile_basis(orders)
        self.assertEqual(basis.mode, "path")
        self.assertEqual(basis.slots, ())
        self.assertEqual(basis.width, sum(map(_phi, orders)))
        state = [0] * basis.width
        keys = [13, 13, -(2**62 - 1), 2**62 - 1, 2203, -1234]
        for k in keys:
            for i, w in basis.encode(k):
                state[i] += w
        for m in orders:
            for q in range(m):
                self.assertEqual(_read(basis.decode(m, q), state), sum(ramanujan_sum_closed(m, q - k) for k in keys))
        for m, primes in ((1, 0), (25, 1), (63, 2), (360, 3), (210, 4)):
            single = compile_basis((m,), mode="path")
            freq = Counter(i for k in range(m) for i, w in single.encode(k))
            self.assertEqual(freq, dict.fromkeys(range(_phi(m)), 2**primes))
            self.assertEqual(single.mean_writes, Fraction(sum(freq.values()), m))

    def test_storage_and_update_counts(self):
        bank = compile_basis(tuple(range(1, 17)))
        self.assertEqual(bank.width, 80)
        self.assertEqual(bank.mean_writes, Fraction(12391, 2002))
        expected = {9: 6, 10: 4, 11: 10, 12: 6, 13: 12, 14: 12, 15: 14, 16: 16}
        self.assertEqual(Counter(m for m, _ in bank.slots), expected)
        self.assertEqual(len(bank.encode(0)), 8)
        for m in (1, 2, 12, 30, 60, 72, 225):
            basis = compile_basis(_closure([m]))
            self.assertEqual(basis.slots, tuple((m, k) for k in range(m)))
            self.assertEqual(basis.mean_writes, 1)
            for k in range(m):
                self.assertEqual(basis.encode(k), ((k, 1),))

    def test_small_mixed_minimum_by_binary_enumeration(self):
        orders = (1, 2, 3)
        words = set()
        for bits in product((0, 1), repeat=5):
            word = tuple(bits[k % 2] ^ bits[2 + k % 3] for k in range(6))
            words.add(word)
        # Greedy minimum-weight basis in the entire binary indicator span.
        self.assertEqual(len(words), 16)
        span = {(0,) * 6}
        cost = 0
        for word in sorted(words, key=sum):
            if word not in span:
                cost += sum(word)
                span |= {tuple(x ^ y for x, y in zip(word, v)) for v in span}
        basis = compile_basis(orders)
        self.assertEqual(span, words)
        self.assertEqual(sum(len(basis.encode(k)) for k in range(6)), cost)
        self.assertEqual(basis.mean_writes, Fraction(cost, 6))

    def test_sparse_rows_and_exact_averages(self):
        for orders in ((1,), (1, 2, 3, 4, 6), (1, 5, 7, 2, 10), (2, 6, 15)):
            for mode in ("auto", "path"):
                basis = compile_basis(orders, mode=mode)
                period = lcm(*orders)
                updates = [basis.encode(k) for k in range(period)]
                self.assertEqual(sum(map(len, updates)), period * basis.mean_writes)
                for row in updates:
                    self.assertTrue(all(abs(w) == 1 for _, w in row))
                rows = updates + [basis.decode(m, q) for m in orders for q in range(m)]
                if basis.mode == "mixed":
                    rows.extend(basis.histogram(m, q) for m in orders for q in range(m))
                for row in rows:
                    self.assertEqual([i for i, _ in row], sorted(dict(row)))
                    self.assertTrue(all(0 <= i < basis.width and type(w) is int and w != 0 for i, w in row))

    def test_horizon_larger_than_int64(self):
        orders = tuple(range(1, 49))
        self.assertGreater(lcm(*orders), 2**63)
        for mode in ("mixed", "path"):
            basis = compile_basis(orders, mode=mode)
            state = dict(basis.encode(-11))
            for m in orders:
                row = basis.decode(m, 123)
                self.assertEqual(sum(w * state.get(i, 0) for i, w in row), ramanujan_sum_closed(m, 134))

    def test_invalid_inputs_and_immutability(self):
        for orders in ((), (0,), (-1,), (1, 1), (1, True), (2.0,), None):
            with self.assertRaises(ValueError):
                compile_basis(orders)
        with self.assertRaises(ValueError):
            compile_basis((1, 6), mode="mixed")
        with self.assertRaises(ValueError):
            compile_basis((2,), mode="unknown")
        with self.assertRaises(ValueError):
            compile_basis((2,)).histogram(2, 0)
        basis = compile_basis((1, 2))
        with self.assertRaises(FrozenInstanceError):
            basis.width = 5
        for x in (None, True, 1.0, 2**62, -(2**62)):
            with self.assertRaises(ValueError):
                basis.encode(x)
            with self.assertRaises(ValueError):
                basis.decode(1, x)
            with self.assertRaises(ValueError):
                basis.histogram(1, x)
        for m in (0, 3, False, 1.0, "2"):
            with self.assertRaises(ValueError):
                basis.decode(m, 0)
            with self.assertRaises(ValueError):
                basis.histogram(m, 0)
