import math
import unittest
from collections import defaultdict
from fractions import Fraction
from importlib.util import find_spec
from itertools import product

from experiments.e10_copy_counter import CopyCounter


def _worlds(period, copies, vocab, length):
    """Enumerate whole noisy motifs, repeat them, then hide arbitrary tokens. Noise = 1/2."""
    symbols = range(vocab)
    joint = defaultdict(lambda: defaultdict(Fraction))
    for first in range(1, copies + 1):
        widths = [first]
        while sum(widths) * period < length:
            widths.append(copies)
        draws = len(widths) * period
        denominator = copies * vocab**period * (2 * vocab) ** draws
        for noisy in product(symbols, repeat=draws):
            stream = ()
            for i, width in enumerate(widths):
                stream += noisy[i * period : (i + 1) * period] * width
            target_mass = [0] * vocab
            for motif in product(symbols, repeat=period):
                matches = sum(a == b for a, b in zip(noisy, motif * len(widths)))
                target_mass[motif[(length - 1) % period]] += (vocab + 1) ** matches
            for prefix in product(*[(x, None) for x in stream[:length]]):
                for a, mass in enumerate(target_mass):
                    joint[prefix][first % copies, a] += Fraction(mass, denominator)
    return joint


def _finite_risks():
    """Expected final-token NLL over all visible six-token prefixes."""
    p, k, v, n = 2, 3, 2, 6
    losses = defaultdict(list)
    total = Fraction()
    for prefix, joint in _worlds(p, k, v, n).items():
        if None in prefix:
            continue
        raw = CopyCounter(p, 1, v)
        unknown = CopyCounter(p, k, v)
        for token in prefix:
            iid = raw.update(token)
            mixed = unknown.update(token)
        z = math.log(math.fsum(math.exp(x / k) for x in iid))
        for (s, a), mass in joint.items():
            known = CopyCounter(p, k, v, origin=s)
            for token in prefix:
                aligned = known.update(token)
            total += mass
            losses["raw"].append(-mass * iid[a])
            losses["divided"].append(-mass * (iid[a] / k - z))
            losses["unknown"].append(-mass * mixed[a])
            losses["known"].append(-mass * aligned[a])
    assert total == 1
    return {name: math.fsum(values) for name, values in losses.items()}


class CopyCounterTests(unittest.TestCase):
    def test_finite_risk_of_partial_and_complete_blocks(self):
        risk = _finite_risks()
        self.assertLess(risk["known"], risk["unknown"])
        self.assertLess(risk["unknown"], risk["divided"])
        self.assertLess(risk["divided"], risk["raw"])

    def test_exhaustive_prefix_likelihood_origin_and_motif(self):
        for p, k, v, limit in ((2, 2, 2, 6), (2, 3, 2, 7), (1, 2, 3, 4), (2, 1, 2, 4)):
            for n in range(1, limit + 1):
                worlds = _worlds(p, k, v, n)
                for prefix in product((*range(v), None), repeat=n):
                    counter = CopyCounter(p, k, v)
                    case = (p, k, v, prefix)
                    if prefix not in worlds:
                        with self.assertRaises(ValueError, msg=case):
                            for token in prefix:
                                counter.update(token)
                        continue
                    for token in prefix:
                        posterior = counter.update(token)
                    joint = worlds[prefix]
                    evidence = sum(joint.values())
                    self.assertAlmostEqual(counter.log_evidence, math.log(evidence), places=12, msg=case)
                    for s, log_prob in enumerate(counter.origin_log_probs):
                        mass = sum(joint[s, a] for a in range(v))
                        self.assertAlmostEqual(math.exp(log_prob), float(mass / evidence), places=12, msg=case)
                    for a, log_prob in enumerate(posterior):
                        mass = sum(joint[s, a] for s in range(k))
                        self.assertAlmostEqual(math.exp(log_prob), float(mass / evidence), places=12, msg=case)

    def test_equal_tokens_do_not_identify_a_copy(self):
        counter = CopyCounter(1, 2, 2)
        counter.update(0)
        posterior = counter.update(0)
        self.assertAlmostEqual(math.exp(counter.origin_log_probs[0]), 8 / 13)
        self.assertAlmostEqual(math.exp(posterior[0]), 21 / 26)

    def test_other_residue_identifies_shared_origin(self):
        counter = CopyCounter(2, 3, 2)
        for token in (0, 1, 1):
            counter.update(token)
        self.assertEqual(counter.origin_log_probs, (-math.inf, 0, -math.inf))
        self.assertAlmostEqual(math.exp(counter.update(1)[1]), 0.9)

    def test_hidden_leaders_empty_blocks_and_partial_blocks(self):
        counter = CopyCounter(1, 4, 2, origin=2)
        for token in (None, 1, None, None, None, None, None, 1, 1):
            posterior = counter.update(token)
        self.assertAlmostEqual(math.exp(posterior[1]), 0.9)
        self.assertAlmostEqual(math.exp(counter.log_evidence), 5 / 16)

    def test_impossible_update_does_not_consume_a_visit(self):
        counter = CopyCounter(1, 2, 2)
        counter.update(0)
        counter.update(1)
        with self.assertRaisesRegex(ValueError, "impossible"):
            counter.update(0)
        self.assertAlmostEqual(math.exp(counter.update(1)[1]), 0.5)
        self.assertAlmostEqual(math.exp(counter.log_evidence), 3 / 32)

    def test_noise_endpoints(self):
        clean = CopyCounter(1, 3, 2, noise=0)
        self.assertEqual(clean.update(1), (-math.inf, 0))
        with self.assertRaisesRegex(ValueError, "impossible"):
            clean.update(0)
        noisy = CopyCounter(1, 2, 2, noise=1)
        noisy.update(0)
        self.assertEqual(noisy.update(1), (-math.log(2),) * 2)
        self.assertEqual(noisy.origin_log_probs, (-math.inf, 0))

    def test_iid_limit_keeps_finite_log_odds(self):
        counter = CopyCounter(1, 1)
        for _ in range(1024):
            posterior = counter.update(3)
        self.assertAlmostEqual(posterior[3] - posterior[4], 1024 * math.log(17), places=10)
        self.assertTrue(math.isfinite(counter.log_evidence))

    def test_invalid_inputs(self):
        for args in ((0, 2), (1, -1), (1, 2, 0), (1, 1.5), (1, 2, 3, math.nan), (1, 2, 3, 1.1)):
            with self.assertRaises(ValueError):
                CopyCounter(*args)
        with self.assertRaises(ValueError):
            CopyCounter(2, 3, origin=3)
        for token in (-1, 2, 1.5):
            with self.assertRaises(ValueError):
                CopyCounter(1, 2, 2).update(token)

    @unittest.skipUnless(find_spec("torch"), "torch not installed")
    def test_aligned_and_iid_match_existing_bayes_nll(self):
        import torch

        from arithscope.tasks import CopiedPeriodicDenoising, PeriodicDenoising, periodic_bayes_nll

        for p in (12, 13):
            for task in (CopiedPeriodicDenoising(periods=(p,)), PeriodicDenoising(periods=(p,))):
                batch = task.sample(1, 117, torch.Generator().manual_seed(9))
                expected = periodic_bayes_nll(batch, task)[0].tolist()
                copies = getattr(task, "copies", 1)
                counter = CopyCounter(p, copies, origin=0)
                unknown = CopyCounter(p, copies)
                tokens = batch.tokens[0].tolist()
                identified = copies == 1
                for t, (token, target, nll) in enumerate(zip(tokens, batch.targets[0].tolist(), expected)):
                    self.assertAlmostEqual(-counter.update(token)[target], nll, places=12)
                    inferred = unknown.update(token)
                    if t >= p and token != tokens[t - p]:
                        identified = True
                    if identified:
                        self.assertEqual(unknown.origin_log_probs[0], 0.0)
                        self.assertAlmostEqual(-inferred[target], nll, places=12)
                self.assertTrue(identified)
