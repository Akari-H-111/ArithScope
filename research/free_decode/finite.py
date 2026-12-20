"""Enumerate every conditional replacement choice on a predictable scalar stream."""

from fractions import Fraction
from math import factorial
import json


def replay(m=2, horizon=7):
    paths = 0
    checked = 0
    variance = Fraction()
    worst = Fraction()

    def visit(reservoir, total, old_error):
        nonlocal paths, checked, variance, worst
        j = len(total) + 1
        if j > horizon:
            variance += old_error**2
            worst = max(worst, abs(old_error))
            paths += 1
            return
        z = Fraction(-1 if old_error > 0 else 1)
        children = []
        for draw in range(j):
            slots = list(reservoir)
            if draw < m:
                slots[draw] = z
            error = j * sum(slots) / m - sum(total) - z
            children.append((slots, error))
        if sum(e for _, e in children) != j * old_error:
            raise ArithmeticError("conditional mean")
        if sum((e - old_error) ** 2 for _, e in children) > Fraction(4 * j * j, m):
            raise ArithmeticError("conditional variance")
        checked += 1
        for slots, error in children:
            visit(slots, total + [z], error)

    initial = [Fraction(-1)] * m
    visit(initial, initial, Fraction())
    bound = Fraction(2 * (horizon * (horizon + 1) - m * (m + 1)), m)
    if paths != factorial(horizon) // factorial(m) or variance > paths * bound:
        raise ArithmeticError("path aggregate")
    return dict(
        slots=m,
        horizon=horizon,
        transitions=checked,
        paths=paths,
        second_moment=str(variance / paths),
        bound=str(bound),
        max_error=str(worst),
    )


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
