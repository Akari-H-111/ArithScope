"""Regenerate the rational witness with python -BS -m research.integer_evidence.fine."""
import json
from fractions import Fraction as Q
from pathlib import Path

from research.integer_evidence.minimax import CLASSES, ORDERS, constraints, dot, exp_negative, reduce_rows, verify


def generate():
    cert = json.loads(Path(__file__).with_name("minimax.json").read_text())
    verify(cert)
    dual = {int(k): v for k, v in cert["dual"].items()}
    rows = constraints()
    mid = {t: sum(exp_negative(1 - sum(row) / 16)) / 2 for t, row in rows.items()}
    error = sum(w * mid[t] for t, w in dual.items()) / sum(abs(w) * mid[t] for t, w in dual.items())
    support = sorted(dual)[:-1]
    pivots, inv = reduce_rows([rows[t] for t in support])
    b = list(map(Q, cert["coefficients"]))
    diff = [mid[t] * (1 - (1 if dual[t] > 0 else -1) * error) - dot(rows[t], b) for t in support]
    for j, r in zip(pivots, inv, strict=True):
        b[j] += dot(r, diff)
    scaled = [round(x * 10**30) for x in b]
    for t, row in rows.items():
        f = exp_negative(1 - sum(row) / 16)
        if max(abs(dot(row, scaled) / 10**30 / x - 1) for x in f) > Q(cert["proof"]["relative_optimum"][1]):
            raise ArithmeticError(t)
    powers = [int(120 * rows[1][m-1]) for m in ORDERS]
    print("import Mathlib.Data.Nat.Basic")
    print("namespace ArithScope.Fixed")
    print("def classes : List ℕ :=", list(CLASSES))
    print("def coeff : List ℕ :=", scaled)
    print("def primitive : List ℤ :=", powers)
    print("def witnesses : List ℕ :=", [CLASSES.index(t) for t in dual])
    print("end ArithScope.Fixed")


if __name__ == "__main__":
    generate()
