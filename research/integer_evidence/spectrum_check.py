"""Run python -S -m research.integer_evidence.spectrum_check from the repository root."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction
from math import prod

from arithscope.arith import divisors, kernel
from experiments.softmax_spectrum import balanced_minimax, normalized_extremizer, positive_spectrum


def extremal_inputs(ratios):
    x = normalized_extremizer(ratios)
    return {
        "indices_low_high": [x.low, x.high],
        "base_probabilities": [x.base_low_probability, x.base_high_probability],
        "unit_output_error": x.error,
    }


def balanced(primes, degree, factor):
    solution = balanced_minimax(primes, degree, factor)
    ramanujan = solution.ramanujan()
    classes = divisors(prod(primes))
    for t in classes:
        matches = sum(t % p == 0 for p in primes)
        if sum(c * kernel(m, t) for m, c in ramanujan.items()) != solution.evaluate(matches):
            raise ArithmeticError("Ramanujan expansion mismatch")
    if not solution.verify():
        raise ArithmeticError("infeasible primal or dual")
    return {
        "degree": degree,
        "basis_width": solution.width,
        "relative_error": solution.error,
        "ratio_range_factor": (1 + solution.error) / (1 - solution.error),
        "binomial_coefficients": solution.coefficients,
        "dual": solution.dual,
        "gcd_classes_checked": len(classes),
        "sharp_normalized": extremal_inputs(solution.ratios()),
    }


def uniform():
    rates = {m: Fraction(1, 16) for m in range(1, 17)}
    s = positive_spectrum(rates)
    reconstruction = s.ratios(tuple(s.mass))
    residual = max(abs(x - 1) for x in reconstruction.values())
    if residual >= Decimal("1e-59"):
        raise ArithmeticError("spectrum reconstruction failed")
    ratios = s.ratios(tuple(rates))
    tail = sum(v for m, v in s.mass.items() if m not in rates)
    if abs(tail - max(abs(x - 1) * s.target[t] for t, x in ratios.items())) >= Decimal("1e-59"):
        raise ArithmeticError("omitted mass mismatch")
    return {
        "rates": rates,
        "additive_rank": s.additive_rank,
        "exponential_rank": s.period,
        "gcd_classes": len(s.mass),
        "min_order_mass": min(s.mass.values()),
        "max_relative_reconstruction_error": residual,
        "truncate_to_input_orders": {
            "omitted_mass": tail,
            "min_ratio": min(ratios.values()),
            "max_ratio": max(ratios.values()),
            "sharp_normalized": extremal_inputs(ratios),
        },
    }


def report():
    primes = (2, 3, 5, 7, 11, 13)
    factor = 2
    with localcontext() as ctx:
        ctx.prec = 64
        return {
            "compute": {
                "backend": "Local Python standard library on CPU",
                "colab_considered": True,
                "selection_reason": "Fraction and Decimal use CPU arithmetic.",
                "decimal_precision": ctx.prec,
            },
            "balanced_crt": {
                "arithmetic": "Exact rational certificates. Square roots and probabilities use Decimal.",
                "primes": primes,
                "factor_per_match": factor,
                "extremizer_indices": "match counts",
                "hierarchy": [balanced(primes, d, factor) for d in range(len(primes) + 1)],
            },
            "uniform_positive_gains": {
                "arithmetic": "Rank from the active orders. Masses and errors use Decimal.",
                "extremizer_indices": "gcd classes",
                **uniform(),
            },
        }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, default=str))
