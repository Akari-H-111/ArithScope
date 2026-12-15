"""Exact state for all unnormalized integer Ramanujan convolutions modulo p**s."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from arithscope import arith


def _orders(orders):
    if not isinstance(orders, (list, tuple, range)):
        raise ValueError("expected a sequence of orders")
    for m in orders:
        arith._require_positive_int(m, "order")
    if not orders or len(orders) != len(set(orders)):
        raise ValueError("expected distinct orders")
    return tuple(orders)


def _check_prime(p):
    arith._require_positive_int(p, "p")
    if arith.factorize(p) != ((p, 1),):
        raise ValueError("p must be prime")


def smith_profile(orders, p: int) -> tuple[int, ...]:
    """Valuations of the nonzero Smith pivots, including ones beyond working precision."""
    orders = _orders(orders)
    _check_prime(p)
    blocks = defaultdict(list)
    for m in orders:
        a = 0
        while m % p == 0:
            m //= p
            a += 1
        blocks[m].append(a)

    profile = []
    for core, levels in blocks.items():
        local = []
        for a in sorted(levels):
            if not a:
                local.append(0)
                continue
            parents = p ** (a - 1)
            free = parents - len(local)
            local.extend([a - 1] * free)
            local.extend([a] * ((p - 1) * parents - free))
        profile.extend(local * arith.euler_phi(core))
    return tuple(sorted(profile))


def _identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def _add(row, other, scale, modulus):
    return [(x + scale * y) % modulus for x, y in zip(row, other)]


def _diagonalize(matrix, powers, profile):
    # Maintain U A P, storing P transposed. Known pivot valuations make unit tests sufficient.
    n, modulus = len(matrix), powers[-1]
    u, pt = _identity(n), _identity(n)
    for k, exponent in enumerate(profile):
        if exponent >= len(powers) - 1:
            break
        pivot = powers[exponent]
        ij = next(((i, j) for i in range(k, n) for j in range(k, n)
                   if matrix[i][j] % powers[exponent + 1]), None)
        if ij is None:
            raise ArithmeticError("missing Smith pivot")
        i, j = ij
        for rows, idx in ((matrix, i), (u, i), (pt, j)):
            rows[k], rows[idx] = rows[idx], rows[k]
        for row in matrix:
            row[k], row[j] = row[j], row[k]
        scale = pow(matrix[k][k] // pivot, -1, modulus)
        for rows in (matrix, u):
            rows[k] = [x * scale % modulus for x in rows[k]]
        for i in range(k + 1, n):
            if matrix[i][k]:
                scale = -(matrix[i][k] // pivot)
                for rows in (matrix, u):
                    rows[i] = _add(rows[i], rows[k], scale, modulus)
        # Column k now has only one nonzero entry.
        for j in range(k + 1, n):
            if matrix[k][j]:
                pt[j] = _add(pt[j], pt[k], -(matrix[k][j] // pivot), modulus)
                matrix[k][j] %= pivot
    for i, row in enumerate(matrix):
        if any(x != (powers[profile[i]] if i == j and profile[i] < len(powers) - 1 else 0)
               for j, x in enumerate(row)):
            raise ArithmeticError("Smith profile disagrees with reduction")
    return u, pt


def _dot(row, column):
    return sum(x * y for x, y in zip(row, column))


@dataclass(frozen=True)
class ModularEvidence:
    """One token class. A variable-length history is represented by one integer in [0, cardinality)."""

    orders: tuple[int, ...]
    modulus: int
    dimension: int
    cardinality: int
    _factors: tuple[tuple[int, int, int], ...]
    _rows: tuple[tuple[int, ...], ...]
    _columns: tuple[tuple[int, ...], ...]

    @classmethod
    def compile(cls, orders, p: int, precision: int) -> ModularEvidence:
        orders = _orders(orders)
        arith._require_positive_int(precision, "precision")
        profile = smith_profile(orders, p)
        powers = [p**i for i in range(precision + 1)]
        modulus = powers[-1]
        n = len(profile)
        # Consecutive rows/columns generate all shifts by the monic cyclotomic recurrences.
        matrix = [[arith.ramanujan_sum_closed(m, q - t) % modulus for t in range(n)]
                  for m in orders for q in range(arith.euler_phi(m))]
        u, pt = _diagonalize(matrix, powers, profile)
        factors = []
        cardinality = 1
        for e in profile:
            if e >= precision:
                break
            radix = powers[precision - e]
            factors.append((powers[e], radix, cardinality))
            cardinality *= radix
        rows = tuple(tuple(x) for x in u[:len(factors)])
        columns = tuple(tuple(x) for x in pt[:len(factors)])
        return cls(orders, modulus, n, cardinality, tuple(factors), rows, columns)

    @property
    def bits(self) -> int:
        return (self.cardinality - 1).bit_length()

    def _validate(self, state):
        if type(state) is not int or not 0 <= state < self.cardinality:
            raise ValueError("invalid packed state")

    def append(self, state: int, position: int, multiplicity: int = 1) -> int:
        self._validate(state)
        arith._require_int(position, "position")
        arith._require_int(multiplicity, "multiplicity")
        column = [arith.ramanujan_sum_closed(m, q - position)
                  for m in self.orders for q in range(arith.euler_phi(m))]
        out = 0
        for row, (divisor, radix, place) in zip(self._rows, self._factors):
            digit, remainder = divmod(_dot(row, column), divisor)
            if remainder:
                raise ArithmeticError("unrepresentable column")
            out += ((state // place + multiplicity * digit) % radix) * place
        return out

    def read(self, state: int, order: int, position: int) -> int:
        self._validate(state)
        arith._require_int(position, "position")
        if type(order) is not int or order not in self.orders:
            raise ValueError("order not in bank")
        row = [arith.ramanujan_sum_closed(order, position - t) for t in range(self.dimension)]
        return sum((state // place % radix) * _dot(row, col)
                   for col, (_, radix, place) in zip(self._columns, self._factors)) % self.modulus

    def signed_read(self, state: int, order: int, position: int, max_items: int) -> int:
        """Requires nonnegative multiplicity at every position and total mass at most max_items."""
        arith._require_int(max_items, "max_items")
        if max_items < 0:
            raise ValueError("negative length bound")
        residue = self.read(state, order, position)
        top = arith.euler_phi(order) * max_items
        low = -(top // (arith.factorize(order)[0][0] - 1)) if order > 1 else 0
        if top - low >= self.modulus:
            raise ValueError("insufficient precision for this bound")
        value = low + (residue - low) % self.modulus
        if value > top:
            raise ValueError("inconsistent length bound")
        return value


def two_error_rank(orders, p, precision, fractional, relative):
    """Rank floor for T = Z + p**precision H + E, all L shifts per order.

    H and p**fractional Z are integral. The Frobenius norm of E is at most
    relative times that of T. The zero-error floor is attained.
    """
    from fractions import Fraction
    from math import ceil, isqrt, lcm

    orders = _orders(orders)
    profile = smith_profile(orders, p)
    arith._require_positive_int(precision, "precision")
    arith._require_int(fractional, "fractional")
    if fractional < 0 or type(relative) not in (Fraction, int) or not 0 <= relative < 1:
        raise ValueError("invalid precision or Frobenius tolerance")
    relative = Fraction(relative)
    period, rank = lcm(*orders), len(profile)
    exact = sum(e < precision for e in profile)
    if not relative:
        return exact
    cost = relative**2 * rank
    sparse = exact - int(cost * period**2 * p**(2 * fractional))
    k = ceil(rank - cost)
    scale = 2**48
    root = isqrt(ceil(Fraction(rank * scale**2, k)))
    if root**2 * k < rank * scale**2:
        root += 1
    bound = (period * (1 + relative * Fraction(root, scale)))**k
    lo, hi = 0, k
    while lo < hi:
        r = (lo + hi) // 2
        if p**(precision * (k - r)) * bound.denominator <= p**(fractional * r) * bound.numerator:
            hi = r
        else:
            lo = r + 1
    return max(sparse, lo)
