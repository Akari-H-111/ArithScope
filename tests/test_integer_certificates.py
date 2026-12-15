import json
import unittest
from fractions import Fraction
from pathlib import Path

from experiments.modular_evidence import two_error_rank
from research.integer_evidence import causal, short_witness
from research.integer_evidence.minimax import verify

ROOT = Path(__file__).resolve().parents[1] / "research" / "integer_evidence"


class CertificateTest(unittest.TestCase):
    def test_exact_one_sided_threshold_and_bad_witness(self):
        expected = json.loads((ROOT / "causal.json").read_text())
        self.assertEqual(causal.main("verify"), expected)
        reference = json.loads((ROOT / "minimax.json").read_text())
        proof = verify(reference)
        dual = {int(k): v for k, v in reference["dual"].items()}
        for key, delta in (("T", 2643), ("separator", {}), ("signed_masses", {"2644": 1})):
            with self.assertRaises(ValueError):
                causal.replay({**expected, key: delta}, reference, proof, dual)

    def test_symmetric_window(self):
        data = json.loads((ROOT / "short.json").read_text())
        self.assertEqual(short_witness.report(), data)
        gap = data["restricted_bound"]
        self.assertEqual(gap["minimum_radius_for_global_minimax_error"], 1698)
        self.assertLess(Fraction(gap["relative_upper"]), Fraction(gap["global_lower"]))

    def test_modular_rank_and_frobenius_error(self):
        # At precision one c_4 vanishes, c_1 and c_2 coincide.
        self.assertEqual(two_error_rank((1, 2, 4), 2, 1, 0, 0), 1)
        self.assertEqual(two_error_rank((1, 2, 4), 2, 2, 0, 0), 2)
        self.assertEqual(two_error_rank((1, 2, 4), 2, 3, 2, Fraction(1, 100)), 4)
        for q in (1, 4, 32):
            self.assertEqual(two_error_rank((1,), 2, q, 0, Fraction(1, 2)), 1)
        with self.assertRaises(ValueError):
            two_error_rank((1,), 2, 1, -1, 0)
