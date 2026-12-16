"""Recompute the robust interval for the 16-order bank using exact rationals."""
import json
from fractions import Fraction as Q
from pathlib import Path

from experiments.robust_moments import radius
from research.integer_evidence.minimax import verify

HERE = Path(__file__).resolve().parent


def intervals():
    doc = json.loads((HERE.parent / "integer_evidence/minimax.json").read_text())
    proof = verify(doc)
    lo, hi = map(Q, proof["relative_optimum"])
    runtime = Q(proof["rational_primal_relative_upper"])
    if not 0 < lo <= hi <= runtime < 1:
        raise ArithmeticError("invalid base bounds")
    for d in (Q(0), Q(1,100), Q(1,10), Q(1,2), Q(99,100)):
        l, u, cap = (radius(x, d) for x in (lo, hi, runtime))
        if not lo <= l <= u <= cap < 1:
            raise ArithmeticError("composition")
        yield dict(delta=str(d), lower=str(l), upper=str(u), original_decoder_cap=str(cap))


if __name__ == "__main__":
    print(json.dumps(list(intervals()), indent=2))
