"""python -BS -m research.integer_evidence.collision"""

import json
from collections import Counter
from fractions import Fraction as Q
from math import gcd
from pathlib import Path

from arithscope.arith import kernel, prime_power_components
from experiments.moment_attention import MomentAttention
from research.integer_evidence.minimax import ORDERS, PERIOD, exp_negative, require, verify


def canonical(g):
    total = 0
    for modulus in prime_power_components(PERIOD):
        complement = PERIOD // modulus
        total += gcd(g, modulus) * complement * pow(complement, -1, modulus)
    return total % PERIOD


def witness(receipt):
    dual = {int(k): v for k, v in receipt["dual"].items()}
    return [(canonical(g), 1 if w > 0 else -1) for g, w in dual.items() for _ in range(abs(w))]


def bound(keys):
    total = [Q(), Q()]
    mass = [Q(), Q()]
    for t, sign in keys:
        lo, hi = exp_negative(1 - sum(kernel(m, t) for m in ORDERS) / len(ORDERS))
        mass[0] += lo
        mass[1] += hi
        total[0] += lo if sign > 0 else -hi
        total[1] += hi if sign > 0 else -lo
    require(0 < total[0] <= total[1], "orientation")
    return total[0] / mass[1], total[1] / mass[0]


def check(receipt, keys):
    proof = verify(receipt)
    coeff = dict(zip(ORDERS, map(Q, receipt["coefficients"]), strict=True))
    limit = Q(proof["rational_primal_relative_upper"])
    dual = Counter()
    for t, sign in keys:
        require(sign in (-1, 1), "values")
        dual[gcd(t, PERIOD)] += sign
    require(dict(dual) == {int(k): v for k, v in receipt["dual"].items()}, "wrong lifted classes")
    for m in ORDERS:
        sides = [Counter(t % m for t, v in keys if v == sign) for sign in (1, -1)]
        require(sides[0] == sides[1], "residue histogram mismatch")
    left, right = (MomentAttention(coeff, relative_bound=limit) for _ in range(2))
    for t, sign in keys:
        left.append(t, sign)
        right.append(t, -sign)
    require(left.snapshot() == right.snapshot(), "distinguishable sketches")
    require(left.read(0) == right.read(0) == 0, "unexpected sketch answer")
    lo, hi = bound(keys)
    a, b = map(Q, proof["relative_optimum"])
    require(a <= lo <= hi <= b <= limit, "gap outside certified interval")
    return {
        "positions": [t for t, v in keys],
        "values": [v for t, v in keys],
        "second_history": "negate every value",
        "query": 0,
        "equal_histogram_bins_per_channel": sum(ORDERS),
        "equal_mixed_counters_per_channel": left.basis.width,
        "sketch_output": 0,
        "positive_target_enclosure": [str(lo), str(hi)],
        "minimax_error": proof["relative_optimum"],
        "rational_decoder_upper": proof["rational_primal_relative_upper"],
    }


def report():
    receipt = json.loads(Path(__file__).with_name("minimax.json").read_text())
    return check(receipt, witness(receipt))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
