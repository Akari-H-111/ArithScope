"""Default-bank minimax witness. Run with -m research.integer_evidence.minimax solve or verify."""

import argparse
import json
import math
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path

from arithscope.arith import divisors, euler_phi, kernel, ramanujan_sum

ORDERS = tuple(range(1, 17))
PERIOD = math.lcm(*ORDERS)
CLASSES = divisors(PERIOD)
TAYLOR = 28
SCALE = 10**30
SPEC = {
    "orders": list(ORDERS),
    "alpha": "1/16",
    "gamma": 1,
    "target": "exp(mean(K_m) - 1)",
    "period": PERIOD,
    "gcd_classes": len(CLASSES),
    "taylor_degree": TAYLOR,
    "enclosure_digits": 30,
    "status": "exploratory",
    "compute": {
        "local": "Apple M2 CPU",
        "colab_considered": True,
        "reason": "The LP and the rational checker run on CPU.",
        "discovery": "SciPy HiGHS dual simplex, then minimize off-support error at fixed active targets.",
        "verification": "Python standard library, exact integer and rational arithmetic",
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exp_negative(x):
    """Bound exp(-x) by inverting a positive series with a geometric remainder."""
    require(isinstance(x, Q) and 0 <= x <= 2, "invalid exponential argument")
    term = total = Q(1)
    for i in range(1, TAYLOR + 1):
        term *= x / i
        total += term
    upper = total + term * x / (TAYLOR + 1) / (1 - x / (TAYLOR + 2))
    return Q(math.floor(SCALE / upper), SCALE), Q(math.ceil(SCALE / total), SCALE)


def normalized_interval(lo, hi):
    """Bound 2e/(1+sqrt(1-e²)) monotonically at both endpoints."""
    require(0 <= lo <= hi < 1, "invalid relative interval")

    def root(e):
        return math.isqrt(math.floor((1 - e * e) * SCALE**2))

    return 2 * lo / (1 + Q(root(lo) + 1, SCALE)), 2 * hi / (1 + Q(root(hi), SCALE))


def reduce_rows(rows):
    """Return pivots and the invertible row transformation in rational arithmetic."""
    n = len(rows)
    transform = [[Q(i == j) for j in range(n)] for i in range(n)]
    work = [list(row) + t for row, t in zip(rows, transform, strict=True)]
    pivots = []
    for col in range(len(rows[0])):
        k = len(pivots)
        pivot = next((i for i in range(k, n) if work[i][col]), None)
        if pivot is None:
            continue
        pivots.append(col)
        work[k], work[pivot] = work[pivot], work[k]
        work[k] = [v / work[k][col] for v in work[k]]
        for j, row in enumerate(work):
            if j != k and row[col]:
                work[j] = [x - row[col] * y for x, y in zip(row, work[k], strict=True)]
        if len(pivots) == n:
            break
    return pivots, [r[-n:] for r in work]


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def constraints():
    # Independent divisor formula for replay. The optimizer uses the closed form instead.
    return {t: [Q(ramanujan_sum(m, t), euler_phi(m)) for m in ORDERS] for t in CLASSES}


def certify(coeff, dual):
    require(len(coeff) == len(ORDERS) and all(isinstance(c, Q) for c in coeff), "invalid primal")
    require(2 <= len(dual) <= 17 and dual.keys() <= set(CLASSES), "invalid support")
    require(all(type(v) is int and v for v in dual.values()) and math.gcd(*dual.values()) == 1, "invalid dual")
    rows = constraints()
    require(all(abs(v) <= 1 for row in rows.values() for v in row), "unbounded basis")
    support = sorted(dual)
    for j in range(len(ORDERS)):
        require(sum(dual[t] * rows[t][j] for t in support) == 0, "dual does not annihilate the basis")

    f = {t: exp_negative(1 - sum(row) / len(row)) for t, row in rows.items()}
    num_lo = sum(v * f[t][v < 0] for t, v in dual.items())
    num_hi = sum(v * f[t][v > 0] for t, v in dual.items())
    den_lo, den_hi = (sum(abs(v) * f[t][i] for t, v in dual.items()) for i in (0, 1))
    lo, hi = num_lo / den_hi, num_hi / den_lo
    require(0 < lo <= hi < 1, "invalid dual objective")
    g = {t: dot(row, coeff) for t, row in rows.items()}
    require(min(g.values()) > 0, "nonpositive surrogate")
    errors = {t: max(abs(g[t] / y - 1) for y in f[t]) for t in CLASSES}
    raw_upper = max(errors.values())
    require(lo <= raw_upper < 1, "invalid primal error")

    # Correct the pivot coefficients exactly on every active row but one.
    # The last equality follows from lambda . F = e |lambda| . F and lambda . K = 0.
    active = support[:-1]
    pivots, inverse = reduce_rows([rows[t] for t in active])
    require(len(pivots) == len(active), "singular active minor")
    for i, row in enumerate(inverse):
        for j, col in enumerate(pivots):
            require(dot(row, (rows[t][col] for t in active)) == int(i == j), "invalid inverse")
    residual = []
    for t in active:
        sign = 1 if dual[t] > 0 else -1
        residual.append(max(abs(y * (1 - sign * e) - g[t]) for y in f[t] for e in (lo, hi)))
    correction = sum(dot(map(abs, row), residual) for row in inverse)
    require(min(coeff) > correction, "corrected coefficient positivity unresolved")
    off_upper = max(errors[t] + correction / f[t][0] for t in CLASSES if t not in dual)
    require(off_upper < lo, "strict off-support slack unresolved")
    norm_lo, norm_hi = normalized_interval(lo, hi)
    raw_norm_hi = normalized_interval(lo, raw_upper)[1]
    require(raw_norm_hi - norm_lo < Q(1, 10**7), "primal and dual too far apart")

    def rounded(x, up=False):
        digits = 18
        scale = 10**digits
        units = (math.ceil if up else math.floor)(scale * x)
        return f"{units // scale}.{units % scale:0{digits}d}"

    return {
        "relative_optimum": [rounded(lo), rounded(hi, True)],
        "normalized_optimum": [rounded(norm_lo), rounded(norm_hi, True)],
        "rational_primal_relative_upper": rounded(raw_upper, True),
        "rational_primal_normalized_upper": rounded(raw_norm_hi, True),
        "corrected_orders": [ORDERS[i] for i in pivots],
        "dependent_class": support[-1],
        "correction_l1_upper": rounded(correction, True),
        "off_support_relative_upper": rounded(off_upper, True),
        "off_support_slack_lower": rounded(lo - off_upper),
    }


def solve():
    import numpy as np
    from scipy.optimize import linprog

    rows = [[kernel(m, t) for m in ORDERS] for t in CLASSES]
    k = np.array(rows, dtype=float)
    f = np.exp(k.mean(axis=1) - 1)

    def fit(mask, equalities=None, rhs=None):
        target = f[mask]
        matrix = np.vstack((k[mask], -k[mask]))
        b = np.r_[target, -target]
        result = linprog(
            [0] * len(ORDERS) + [1],
            np.c_[matrix, -abs(b)],
            b,
            equalities,
            rhs,
            bounds=(None, None),
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        require(result.success, result.message)
        return result

    result = fit(slice(None))
    support = sorted({int(i % len(f)) for i in np.flatnonzero(abs(result.ineqlin.marginals) > 1e-8)})
    pivots, transform = reduce_rows([rows[i] for i in support])
    require(len(pivots) == len(support) - 1, "expected a one-dimensional dual kernel")
    null = transform[-1]
    den = math.lcm(*(v.denominator for v in null))
    weights = [int(v * den) for v in null]
    scale = math.gcd(*weights) * (1 if np.dot(weights, f[support]) > 0 else -1)
    dual = {CLASSES[i]: v // scale for i, v in zip(support, weights, strict=True)}
    mask = np.ones(len(f), dtype=bool)
    mask[support] = False
    rhs = f[support] * (1 - result.fun * np.sign(list(dual.values())))
    refined = fit(mask, np.c_[k[support], np.zeros(len(support))], rhs)
    coeff = [Q(float(v)) for v in refined.x[:-1]]
    return {
        "spec": deepcopy(SPEC),
        "coefficients": list(map(str, coeff)),
        "dual": {str(t): v for t, v in dual.items()},
        "proof": certify(coeff, dual),
    }


def verify(receipt):
    require(set(receipt) == {"spec", "coefficients", "dual", "proof"} and receipt["spec"] == SPEC, "invalid spec")
    coeff = [Q(x) for x in receipt["coefficients"]]
    require(list(map(str, coeff)) == receipt["coefficients"], "noncanonical coefficients")
    dual = {int(k): v for k, v in receipt["dual"].items()}
    require({str(k): v for k, v in dual.items()} == receipt["dual"], "noncanonical support")
    proof = certify(coeff, dual)
    require(proof == receipt["proof"], "proof summary mismatch")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("solve", "verify"))
    args = parser.parse_args()
    if args.command == "solve":
        data = solve()
    else:
        data = verify(json.loads(Path(__file__).with_name("minimax.json").read_text()))
    print(json.dumps(data, indent=2))
