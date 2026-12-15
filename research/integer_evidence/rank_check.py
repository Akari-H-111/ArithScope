"""python -BS -m research.integer_evidence.rank_check"""

import json
from fractions import Fraction
from math import lcm

from experiments.integer_basis import compile_basis
from experiments.modular_evidence import ModularEvidence, smith_profile, two_error_rank


def report():
    orders = tuple(range(1, 17))
    rows = []
    for q in (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 256):
        exact = two_error_rank(orders, 2, q, 0, 0)
        at = ModularEvidence.compile(orders, 2, q)
        prev = ModularEvidence.compile(orders, 2, q - 1).bits if q > 1 else 0
        if at.bits - prev != exact:
            raise ArithmeticError("incorrect increment")
        mixed = two_error_rank(orders, 2, q, 4, Fraction(1, 10))
        if not 0 <= mixed <= exact:
            raise ArithmeticError("inconsistent lower bound")
        rows.append(dict(q=q, image_bits=at.bits, exact_minimum_rank=exact, mixed_lower_bound=mixed))

    basis = compile_basis(orders)
    return dict(
        orders=orders, period=lcm(*orders), dimension=basis.width, shifts="full period per order",
        prime=2, mixed_fractional=4, mixed_relative="1/10", rows=rows,
        valuations=smith_profile(orders, 2), mean_writes=str(basis.mean_writes),
        path_mean_writes=str(compile_basis(orders, mode="path").mean_writes),
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
