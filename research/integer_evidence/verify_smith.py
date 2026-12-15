"""Run with python -BS -m research.integer_evidence.verify_smith from the repository root."""

from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
import json
from math import gcd, lcm

PRIMES = (2, 3, 5, 7, 11, 13, 17)
CONTROLS = (
    (1, 8, 32),
    (2, 16, 64),
    (1, 9, 81),
    (3, 27),
    (1, 25),
    (5, 25),
    (1, 49),
    (1, 2, 3, 4, 6, 8, 12, 16, 24, 48),
    (1, 2, 5, 10, 15, 25, 30, 50),
    (3, 6, 9, 12, 24, 27, 36, 54),
    (4, 8, 10, 12, 16, 18, 20, 32, 48),
    (2, 3, 4, 5, 7, 8, 9, 11, 13, 16),
    tuple(range(1, 17)),
)


@cache
def cycle(m):
    # Sum over all orders dividing m, then remove the proper divisors.
    values = [m] + [0] * (m - 1)
    for d in range(1, m):
        if m % d == 0:
            smaller = cycle(d)
            values = [x - smaller[j % d] for j, x in enumerate(values)]
    return tuple(values)


def convolution(orders):
    degree = sum(sum(gcd(j, m) == 1 for j in range(m)) for m in orders)
    period = lcm(*orders)
    width = period if period <= 840 else degree
    rows = []
    for m in orders:
        kernel = cycle(m)
        rows.extend([kernel[(q - t) % m] for t in range(width)] for q in range(m))
    if width < period:
        # Newton identities suggest a monic recurrence. Check it for every q,
        # so a shift of q proves the same integer relation for every later column.
        sums = [sum(cycle(m)[j % m] for m in orders) for j in range(degree + 1)]
        coeff = [1]
        for n in range(1, degree + 1):
            c, remainder = divmod(-sum(coeff[n - k] * sums[k] for k in range(1, n + 1)), n)
            if remainder:
                raise ArithmeticError((orders, n, remainder))
            coeff.append(c)
        next_column = (cycle(m)[(q - degree) % m] for m in orders for q in range(m))
        for row, x in zip(rows, next_column, strict=True):
            if x + sum(coeff[degree - j] * y for j, y in enumerate(row)):
                raise ArithmeticError((orders, "column recurrence"))
    return rows, degree, period


def smith_valuations(rows, p):
    """Eliminate over the integers localized at p, without truncating at a chosen precision."""
    work = [row[:] for row in rows]
    level = 0
    exponents = []
    while work and work[0]:
        pivot = next(((i, j) for i, row in enumerate(work) for j, x in enumerate(row) if x % p), None)
        if pivot is None:
            if not any(map(any, work)):
                break
            work = [[x // p for x in row] for row in work]
            level += 1
            continue

        i, j = pivot
        basis = work.pop(i)
        unit = basis.pop(j)
        for r, row in enumerate(work):
            factor = row.pop(j)
            if factor:
                # The pivot is a unit. Clear its column and cancel only unit content.
                reduced = [unit * x - factor * y for x, y in zip(row, basis, strict=True)]
                content = gcd(*reduced)
                if content > 1:
                    while content % p == 0:
                        content //= p
                    if content > 1:
                        reduced = [x // content for x in reduced]
                work[r] = reduced
        exponents.append(level)
    return tuple(exponents)


def image_size(rows, modulus):
    return len(
        {
            tuple(sum(a * x for a, x in zip(row, vector, strict=True)) % modulus for row in rows)
            for vector in product(range(modulus), repeat=len(rows[0]))
        }
    )


def audit(profile):
    subsets = [tuple(m for m in range(1, 9) if mask & (1 << (m - 1))) for mask in range(1, 256)]
    checks = Counter()
    digest = sha256()
    examples = []
    for orders in subsets + list(CONTROLS):
        rows, rank, period = convolution(orders)
        width = len(rows[0])
        checks["full_period" if width == period else "verified_recurrence"] += 1
        record = dict(orders=orders, rank=rank, rows=len(rows), columns=width, period=period, multiplicities={})
        for p in PRIMES:
            got = smith_valuations(rows, p)
            expected = profile(orders, p)
            if len(got) != rank or got != expected:
                raise AssertionError((orders, p, rank, got, expected))
            checks["profiles"] += 1
            checks["nonzero_smith_factors_across_primes"] += len(got)
            record["multiplicities"][p] = [got.count(j) for j in range(1 + max(got))]
            if period <= 4 and p <= 5:
                for k in range(1, 4):
                    modulus = p**k
                    if modulus > 9:
                        break
                    size = image_size(rows, modulus)
                    model = p ** sum(max(0, k - e) for e in got)
                    if size != model:
                        raise AssertionError((orders, modulus, size, model))
                    checks["image_sizes"] += 1
                    checks["image_inputs"] += modulus**width
        digest.update((json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode())
        if orders in CONTROLS:
            examples.append(record)
    return {
        "evidence": "exact finite computation",
        "grid": {"orders": "nonempty subsets of 1..8", "subsets": len(subsets), "primes": PRIMES},
        "matrix": "rows (m,q) for 0 <= q < m, columns t, entries c_m(q-t)",
        "multiplicities": "entry j counts nonzero Smith factors of valuation j",
        "image_grid": {"max_period": 4, "moduli": [2, 3, 4, 5, 8, 9]},
        "controls": examples,
        "checks": dict(checks),
        "records_sha256": digest.hexdigest(),
        "status": "pass",
    }


if __name__ == "__main__":
    from experiments.modular_evidence import smith_profile

    print(json.dumps(audit(smith_profile), indent=2, sort_keys=True))
