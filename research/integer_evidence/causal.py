"""python -BS -m research.integer_evidence.causal verify. Discovery uses Python with SciPy and solve."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from arithscope.arith import kernel
from research.integer_evidence.minimax import ORDERS, PERIOD, exp_negative, reduce_rows, require, verify

HERE = Path(__file__).resolve().parent
BINS = [(m, r) for m in ORDERS for r in range(m)]


def sign(x):
    return (x > 0) - (x < 0)


def solve(dual):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, vstack

    def system(horizon):
        lags = [t for t in range(horizon + 1) if math.gcd(t, PERIOD) in dual]
        signs = [sign(dual[math.gcd(t, PERIOD)]) for t in lags]
        col = np.arange(len(lags))
        rows = np.hstack([m * (m - 1) // 2 + np.asarray(lags) % m for m in ORDERS])
        shape = len(BINS), len(lags)
        data = np.tile(signs, len(ORDERS))
        return lags, signs, coo_matrix((data, (rows, np.tile(col, len(ORDERS)))), shape=shape).tocsr()

    def hull(horizon):
        lags, signs, a = system(horizon)
        unit = np.ones(len(lags))
        lp = linprog(unit, A_eq=vstack((a, unit)), b_eq=[0] * len(BINS) + [1], method="highs-ds")
        require(lp.status in (0, 2), lp.message)
        return lp, lags, signs, a

    low, high = 0, 1
    while not hull(high)[0].success:
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        if hull(mid)[0].success:
            high = mid
        else:
            low = mid

    lp, lags, signs, a = hull(high)
    support = np.flatnonzero(lp.x > 1e-9)
    rows = [[Q(int(x)) for x in row] for row in a[:, support].T.toarray()]
    pivots, transform = reduce_rows(rows)
    require(len(pivots) + 1 == len(rows), "expected nullity one")
    vector = transform[-1]
    common = math.lcm(*(v.denominator for v in vector))
    values = [int(common * v) for v in vector]
    scale = math.gcd(*values) * sign(values[0])
    witness = {str(lags[j]): signs[j] * (v // scale) for j, v in zip(support, values, strict=True)}

    _, _, a = system(low)
    lp = linprog(np.zeros(len(BINS)), -a.T, -np.ones(a.shape[1]), bounds=(None, None), method="highs-ds")
    require(lp.success, lp.message)
    for k in range(6):
        z = np.rint(lp.x * 2**k).astype(np.int64)
        if min(a.T @ z) >= 1:
            separator = {f"{m},{r}": int(v) for (m, r), v in zip(BINS, z, strict=True) if v}
            return {"T": high, "signed_masses": witness, "separator": separator}
    raise ArithmeticError("no integer separator")


def replay(cert, reference, proof, dual):
    tmax = cert["T"]
    require(type(tmax) is int and 0 < tmax < PERIOD, "invalid horizon")
    witness = {int(t): x for t, x in cert["signed_masses"].items()}
    require({str(t): x for t, x in witness.items()} == cert["signed_masses"], "invalid lag")
    require(max(witness) == tmax and min(witness) >= 0, "lag outside horizon")
    classes = Counter()
    for t, w in witness.items():
        g = math.gcd(t, PERIOD)
        require(type(w) is int and w and g in dual and sign(w) == sign(dual[g]), "invalid signed mass")
        classes[g] += w
    require(dict(classes) == dual, "class totals differ from the optimal dual")
    for m, r in BINS:
        require(sum(w for t, w in witness.items() if t % m == r) == 0, "unequal histograms")

    z = cert["separator"]
    require(z.keys() <= {f"{m},{r}" for m, r in BINS}, "invalid bin")
    require(all(type(v) is int and v for v in z.values()), "invalid separator")
    entries = {(m, r): z.get(f"{m},{r}", 0) for m, r in BINS}
    coeff = list(map(Q, reference["coefficients"]))
    step = Q(1, 10**8)
    errors, margins, cache = [], [], {}
    for t in range(tmax):
        g = math.gcd(t, PERIOD)
        h = sum(entries[m, t % m] for m in ORDERS)
        if g in dual:
            margins.append(sign(dual[g]) * h)
        if g not in cache:
            row = [kernel(m, g) for m in ORDERS]
            base = sum(x * y for x, y in zip(row, coeff, strict=True))
            cache[g] = base, exp_negative(1 - sum(row) / len(ORDERS))
        base, interval = cache[g]
        candidate = base + step * h
        errors.append(max(abs(candidate / y - 1) for y in interval))

    require(min(margins) >= 1, "separator sign")
    upper = max(errors)
    lower = Q(proof["relative_optimum"][0])
    require(upper < lower, "no strict improvement on shorter lags")
    return {
        "scope": "Nonnegative masses, scalar values in [-1,1], lags 0..T, residue mass and value sums.",
        "global_error": proof["relative_optimum"],
        "witness_mass": sum(map(abs, witness.values())),
        "histogram_bins": len(BINS),
        "separator_nonzeros": len(z),
        "shorter_horizon": tmax - 1,
        "active_lags_checked": len(margins),
        "minimum_signed_margin": min(margins),
        "perturbation": str(step),
        "max_error_lag": errors.index(upper),
        "shorter_relative_upper": str(upper),
        "strict_improvement_lower": str(lower - upper),
    }


def main(command):
    reference = json.loads((HERE / "minimax.json").read_text())
    proof = verify(reference)
    dual = {int(k): v for k, v in reference["dual"].items()}
    data = solve(dual) if command == "solve" else json.loads((HERE / "causal.json").read_text())
    result = replay(data, reference, proof, dual)
    if command == "verify":
        require(result == data["checks"], "summary mismatch")
    return {**data, "checks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("solve", "verify"))
    print(json.dumps(main(parser.parse_args().command), indent=2))
