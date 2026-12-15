"""python -BS -m research.integer_evidence.short_witness"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import ceil, gcd, prod
from pathlib import Path

from arithscope.arith import kernel
from research.integer_evidence.collision import check
from research.integer_evidence.minimax import ORDERS, PERIOD, exp_negative, require, verify

NEGATIVE = (60, 396, 1170, 1232, 1456)

# Even residue indicators. Discovery minimized the coefficient l1 norm
# subject to sign(dual[gcd(t, PERIOD)]) * H(t) >= 1 at active offsets.
SEPARATOR = (
    (3, 1, 26), (4, 2, 25), (5, 0, -6), (7, 0, 3), (7, 2, 20), (8, 4, -11), (9, 4, 30),
    (11, 1, 16), (11, 2, 6), (11, 3, -4), (11, 4, -24), (11, 5, 26),
    (13, 0, 4), (13, 1, 10), (13, 2, -10), (13, 3, -30), (13, 4, 20), (13, 5, -10),
    (15, 1, -10), (15, 4, 20), (15, 6, 10), (15, 7, 40), (16, 6, 10),
)
ETA = Q(9, 100_000_000)


def positions(g, radius):
    return tuple(t for t in range(-(radius // g) * g, radius + 1, g) if gcd(t, PERIOD) == g)


def independent(groups):
    for neg in product(*(groups[g] for g in NEGATIVE)):
        residues = {m: {v % m for v in neg} for m in ORDERS}

        def fits(t, residues=residues):
            return all(t % m in allowed for m, allowed in residues.items())

        singles = tuple(filter(fits, groups[6]))
        if singles:
            pairs = combinations_with_replacement(filter(fits, groups[4]), 2)
            for (a, b), c in product(pairs, singles):
                yield (a, b, c, 0, 0), neg


def repeated(groups):
    # Only class 4 has gcd 4 with 16 on the positive side. Its two
    # copies are also the only entries coprime to 3 modulo 9 and 15.
    by_residues = defaultdict(list)
    for a in groups[4]:
        by_residues[a % 16, a % 9, a % 15].append(a)
    singles = set(groups[6])
    for g, h in product(groups[1232], groups[1456]):
        if g % 9 != h % 9 or g % 15 != h % 15:
            continue
        for d, e in product(groups[60], groups[396]):
            if d % 16 != e % 16:
                continue
            for a in by_residues.get((d % 16, g % 9, g % 15), ()):
                if (d % 13, e % 13, g % 13).count(a % 13) < 2:
                    continue
                for f in groups[1170]:
                    if (d % 7, e % 7, f % 7).count(a % 7) < 2:
                        continue
                    # The two sums coincide modulo PERIOD and differ by at most 10 * radius.
                    c = d + e + f + g + h - 2 * a
                    if c in singles:
                        yield (a, a, c, 0, 0), (d, e, f, g, h)


def search(receipt, radius, *, one_position_per_class):
    dual = {int(k): v for k, v in receipt["dual"].items()}
    require(dual == {4: 2, 6: 1, PERIOD: 2, **dict.fromkeys(NEGATIVE, -1)}, "unexpected dual")
    require(0 < 10 * radius < PERIOD, "search radius")
    groups = {g: positions(g, radius) for g in dual}
    require(groups[PERIOD] == (0,), "origin")
    candidates = repeated if one_position_per_class else independent
    checked = 0
    solutions = []
    for pos, neg in candidates(groups):
        checked += 1
        if all(sorted(x % m for x in pos) == sorted(x % m for x in neg) for m in ORDERS):
            solutions.append((max(map(abs, pos + neg)), pos, neg))
    require(solutions, "no witness in the search interval")
    optimum, pos, neg = min(solutions)
    keys = [(x, 1) for x in pos] + [(x, -1) for x in neg]
    return {
        "one_position_per_class": one_position_per_class,
        "inclusive_search_radius": radius,
        "negative_tuples_before_filtering": prod(len(groups[g]) for g in NEGATIVE),
        "full_histogram_tests": checked,
        "solutions_in_interval": len(solutions),
        "minimizers": sum(r == optimum for r, _, _ in solutions),
        "minimum_max_abs_position": optimum,
        "distinct_positions": len(set(pos + neg)),
        "witness": check(receipt, keys),
    }


def restricted_bound(receipt, witness):
    keys = list(zip(witness["positions"], witness["values"], strict=True))
    require(check(receipt, keys) == witness, "invalid upper-radius witness")
    radius = max(abs(t) for t, _ in keys) - 1
    proof = verify(receipt)
    lower = Q(proof["relative_optimum"][0])
    dual = {int(k): v for k, v in receipt["dual"].items()}
    coeff = list(map(Q, receipt["coefficients"]))
    require(all(m in ORDERS and 0 <= r <= m // 2 and type(v) is int for m, r, v in SEPARATOR), "bad separator")
    targets = {}
    margins = []
    errors = []
    for t in range(radius + 1):
        g = gcd(t, PERIOD)
        if g not in targets:
            row = [kernel(m, g) for m in ORDERS]
            base = sum(k * c for k, c in zip(row, coeff, strict=True))
            targets[g] = base, exp_negative(1 - sum(row) / len(ORDERS))
        base, interval = targets[g]
        h = sum(v for m, r, v in SEPARATOR if t % m in (r, (-r) % m))
        if g in dual:
            margins.append(h if dual[g] > 0 else -h)
        adjusted = base + ETA * h
        require(adjusted > 0, "nonpositive restricted surrogate")
        errors.append(max(abs(adjusted / endpoint - 1) for endpoint in interval))
    require(min(margins) >= 1, "wrong sign on the active support")
    upper = max(errors)
    rounded = ceil(upper * 10**18)
    require(Q(rounded, 10**18) < lower, "no strict improvement")
    return {
        "scope": "Nonnegative masses with positive total, value norms at most one, all residue observations.",
        "minimum_radius_for_global_minimax_error": radius + 1,
        "checked_absolute_offsets": [0, radius],
        "symmetry": "Both F and G are even.",
        "surrogate": "Raw rational coefficients of minimax.json in the K_m basis plus eta times H.",
        "separator_basis": "Triples [m,r,c] contribute c when t is congruent to r or -r mod m.",
        "separator": list(map(list, SEPARATOR)),
        "eta": str(ETA),
        "active_absolute_offsets": len(margins),
        "minimum_signed_margin": min(margins),
        "maximizing_absolute_offset_for_bound": errors.index(upper),
        "relative_upper_rational": str(upper),
        "relative_upper": f"0.{rounded:018d}",
        "global_lower": proof["relative_optimum"][0],
        "strict_gap_lower_rational": str(lower - upper),
    }


def report():
    receipt = json.loads(Path(__file__).with_name("minimax.json").read_text())
    independent_result = search(receipt, 1698, one_position_per_class=False)
    return {
        "scope": "Fixed minimax dual, ten unit signed entries, integer offsets from query zero, equal residue histograms.",
        "counting": "Unordered within each class, counting reflected histories separately.",
        "period": PERIOD,
        "orders": list(ORDERS),
        "minimum_distinct_positions": len(receipt["dual"]),
        "independent": independent_result,
        "restricted_bound": restricted_bound(receipt, independent_result["witness"]),
        "repeated": search(receipt, 13552, one_position_per_class=True),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
