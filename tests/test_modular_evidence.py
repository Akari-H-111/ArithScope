"""Exact tests for the packed modular readout against the independent divisor oracle."""

import unittest
from itertools import product
from math import lcm
from random import Random

from experiments.modular_evidence import ModularEvidence, smith_profile
from reference.arithmetic_reference import euler_phi, ramanujan_sum


def _direct(history, m, q):
    return sum(count * ramanujan_sum(m, q - t) for t, count in history)


class ModularEvidenceTests(unittest.TestCase):
    def test_smith_profiles_preserve_gaps_and_order_independence(self):
        for orders, p, expected in (
            ((8,), 2, (2, 2, 2, 2)),
            ((1, 8), 2, (0, 2, 2, 2, 3)),
            ((1, 9), 3, (0, 1, 1, 2, 2, 2, 2)),
            ((3, 6, 12), 2, (0, 0, 1, 1, 2, 2, 2, 2)),
            ((1, 2, 4, 8), 2, (0, 1, 2, 2, 3, 3, 3, 3)),
            ((1, 2, 4, 8), 3, (0,) * 8),
        ):
            self.assertEqual(smith_profile(orders, p), expected)
            self.assertEqual(smith_profile(orders[::-1], p), expected)

    def test_all_packed_states_match_distinct_images(self):
        for orders, p, precision in (
            ((1,), 5, 2),
            ((2,), 3, 2),
            ((1, 2), 2, 3),
            ((3,), 3, 2),
            ((4,), 2, 1),
            ((1, 4), 2, 2),
            ((4, 2, 1), 2, 2),
            ((2, 3, 6), 2, 1),
            ((6, 3), 3, 1),
        ):
            codec = ModularEvidence.compile(orders, p, precision)
            modulus = p**precision
            updates = range(lcm(*orders))
            queries = [(m, q) for m in orders for q in range(m)]
            matrix = [[ramanujan_sum(m, q - t) for t in updates] for m, q in queries]
            images = {}
            for counts in product(range(modulus), repeat=len(updates)):
                state = 0
                for t, count in enumerate(counts):
                    state = codec.append(state, t, count)
                output = tuple(sum(a * b for a, b in zip(row, counts, strict=True)) % modulus for row in matrix)
                if state not in images:
                    images[state] = tuple(codec.read(state, m, q) for m, q in queries)
                self.assertEqual(images[state], output)
            self.assertEqual(len(set(images.values())), len(images))
            self.assertEqual(sorted(images), list(range(codec.cardinality)))
            self.assertEqual(codec.bits, (len(images) - 1).bit_length())

    def test_zero_image(self):
        for orders, p, precision in (((8, 16), 2, 2), ((9, 18), 3, 1), ((25,), 5, 1)):
            codec = ModularEvidence.compile(orders, p, precision)
            self.assertEqual((codec.cardinality, codec.bits), (1, 0))
            self.assertEqual(codec.append(0, -3, -(2**128)), 0)
            self.assertEqual(codec.append(0, 5), 0)
            for m in orders:
                self.assertEqual(codec.read(0, m, -1), 0)
                self.assertEqual(codec.signed_read(0, m, 1, 0), 0)
            with self.assertRaises(ValueError):
                codec.append(1, 0)

    def test_gapped_and_sparse_banks_against_each_prefix(self):
        rng = Random(12731)
        banks = [((8, 1, 32), 2, 4), ((27, 3, 6), 3, 3), ((25, 1, 10), 5, 3), (tuple(range(1, 17)), 2, 6)]
        for p in (2, 3, 5, 7):
            for _ in range(2):
                banks.append((tuple(rng.sample(range(1, 24), 4)), p, rng.randint(1, 5)))
        high = 2**62 - 1
        for orders, p, precision in banks:
            codec = ModularEvidence.compile(list(orders), p, precision)
            self.assertEqual(codec.modulus, p**precision)
            self.assertEqual(codec.dimension, sum(map(euler_phi, orders)))
            history = []
            state = 0
            updates = [(-high, 1), (-high, 2**100 + 37), (high, -(3**81)), (0, 0)]
            updates.extend((rng.randint(-high, high), rng.randint(-1000, 1000)) for _ in range(6))
            for t, count in updates:
                state = codec.append(state, t, count)
                self.assertIn(state, range(codec.cardinality))
                history.append((t, count))
                for m in orders:
                    q = rng.randint(-high, high)
                    self.assertEqual(codec.read(state, m, q), _direct(history, m, q) % codec.modulus)
            for m in orders:
                for q in range(m):
                    self.assertEqual(codec.read(state, m, q), _direct(history, m, q) % codec.modulus)
            self.assertEqual(codec.append(state, -1, codec.modulus), state)
            for t, count in updates:
                state = codec.append(state, t, -count)
            self.assertEqual(state, 0)

    def test_signed_lift_and_sharp_length_boundary(self):
        codec = ModularEvidence.compile((1, 2, 3, 5, 9, 12), 3, 5)
        history = [(-5, 3), (14, 1), (-5, 2)]
        state = 0
        for t, count in history:
            state = codec.append(state, t, count)
        for m in codec.orders:
            for q in range(-m, 0):
                self.assertEqual(codec.signed_read(state, m, q, 6), _direct(history, m, q))
        with self.assertRaises(ValueError):
            codec.signed_read(state, 1, 0, 5)

        # For order 5 the interval is [-n,4n]. At n=1 both endpoints agree modulo 5.
        small = ModularEvidence.compile((5,), 5, 1)
        with self.assertRaises(ValueError):
            small.signed_read(small.append(0, 0), 5, 0, 1)
        larger = ModularEvidence.compile((5,), 3, 3)
        state = larger.append(0, 0, 5)
        self.assertEqual(larger.signed_read(state, 5, 0, 5), 20)
        self.assertEqual(larger.signed_read(state, 5, -1, 5), -5)

    def test_invalid_inputs(self):
        for orders in (None, 3, (), (0,), (-1,), (2, 2), (True,), (2.0,), ("3",), ([2],)):
            with self.assertRaises(ValueError):
                ModularEvidence.compile(orders, 2, 1)
            with self.assertRaises(ValueError):
                smith_profile(orders, 2)
        for p in (False, -2, 0, 1, 2.0, 4, 9, 121):
            with self.assertRaises(ValueError):
                ModularEvidence.compile((1,), p, 2)
        for precision in (True, 0, -1, 2.0):
            with self.assertRaises(ValueError):
                ModularEvidence.compile((1,), 2, precision)
        codec = ModularEvidence.compile((1, 2), 2, 3)
        for state in (True, 0.0, -1, codec.cardinality):
            with self.assertRaises(ValueError):
                codec.append(state, 0)
            with self.assertRaises(ValueError):
                codec.read(state, 1, 0)
        for bad in (True, 1.0, None, "1"):
            with self.assertRaises(ValueError):
                codec.append(0, bad)
            with self.assertRaises(ValueError):
                codec.append(0, 0, bad)
            with self.assertRaises(ValueError):
                codec.read(0, 1, bad)
            with self.assertRaises(ValueError):
                codec.signed_read(0, 1, 0, bad)
        for m in (True, 1.0, 0, 3):
            with self.assertRaises(ValueError):
                codec.read(0, m, 0)
        with self.assertRaises(ValueError):
            codec.signed_read(0, 1, 0, -1)
