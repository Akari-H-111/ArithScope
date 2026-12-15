"""Integer coordinates for streaming Ramanujan sums."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from arithscope.arith import divisors, euler_phi, factorize, mobius

Row = tuple[tuple[int, int], ...]


def _check_position(position: int) -> None:
    if type(position) is not int or abs(position) >= 2**62:
        raise ValueError("positions must be integers with |position| < 2**62")


def _path(m: int, position: int, start: int, *, read: bool) -> Row:
    row = ((0, 1),)
    for p, a in factorize(m):
        stride = p ** (a - 1)
        digit, low = divmod(position % (stride * p), stride)
        # Path incidence and its dual on the p possible high digits.
        if read:
            edges = tuple((i, stride * (p * (digit <= i) - i - 1)) for i in range(p - 1))
        else:
            edges = tuple((i, v) for i, v in ((digit - 1, -1), (digit, 1)) if 0 <= i < p - 1)
        row = tuple(
            ((k * stride + low) * (p - 1) + i, w * v)
            for k, w in row for i, v in edges
        )
    return tuple((start + k, w) for k, w in row)


def _anchor(m: int, residue: int) -> int:
    """Order after deleting leading default digits in each CRT factor."""
    order = m
    for p, a in factorize(m):
        for level in reversed(range(a)):
            if residue // p**level % p != p - 1:
                break
            order //= p
    return order


def _sparse(weights: dict[int, int]) -> Row:
    return tuple(sorted((i, w) for i, w in weights.items() if w))


@dataclass(frozen=True, slots=True)
class Basis:
    orders: tuple[int, ...]
    mode: str
    width: int
    mean_writes: Fraction
    slots: Row
    _lookup: Row = field(repr=False)
    _groups: tuple[tuple[int, tuple[int, ...]], ...] = field(repr=False)

    def _index(self, m: int) -> int:
        if type(m) is int:
            k = bisect_left(self._lookup, (m, 0))
            if k < len(self._lookup) and self._lookup[k][0] == m:
                return self._lookup[k][1]
        raise ValueError(f"order {m!r} is outside this bank")

    def encode(self, position: int) -> Row:
        _check_position(position)
        if self.mode == "path":
            return tuple(pair for m, start in self._lookup for pair in _path(m, position, start, read=False))
        return tuple((i, 1) for m, group in self._groups if (i := group[position % m]) >= 0)

    def _add_histogram(self, out: dict[int, int], d: int, residue: int, weight: int) -> None:
        pending = [(d, residue, weight)]
        while pending:
            d, r, w = pending.pop()
            m, group = self._groups[self._index(d)]
            if m == d and group[r] >= 0:
                i = group[r]
                out[i] = out.get(i, 0) + w
                continue
            for p, a in factorize(d):
                if r // (p ** (a - 1)) % p == p - 1:
                    # A missing child is its parent minus all siblings in this CRT fiber.
                    step = d // p
                    parent = r % step
                    pending.append((step, parent, w))
                    pending.extend((d, s, -w) for s in range(parent, d, step) if s != r)
                    break
            else:
                # All refinements have anchor f with d | f | m, hence M(f) = m.
                for s in range(r, m, d):
                    i = group[s]
                    out[i] = out.get(i, 0) + w

    def histogram(self, d: int, position: int) -> Row:
        """Read the number of keys congruent to position modulo d."""
        if self.mode != "mixed":
            raise ValueError("histogram recovery requires a mixed basis")
        _check_position(position)
        self._index(d)
        weights: dict[int, int] = {}
        self._add_histogram(weights, d, position % d, 1)
        return _sparse(weights)

    def decode(self, m: int, position: int) -> Row:
        """Read the unnormalized sum of c_m(position - key)."""
        _check_position(position)
        start = self._index(m)
        if self.mode == "path":
            return _path(m, position, start, read=True)
        weights: dict[int, int] = {}
        for d in divisors(m):
            w = d * mobius(m // d)
            if w:
                self._add_histogram(weights, d, position % d, w)
        return _sparse(weights)


def compile_basis(orders: tuple[int, ...], *, mode: str = "auto") -> Basis:
    """Select residue indicators for divisor-closed banks and path coordinates otherwise."""
    if not isinstance(orders, Sequence) or not orders or any(type(m) is not int or m < 1 for m in orders):
        raise ValueError("orders must be a nonempty sequence of positive integers")
    orders = tuple(orders)
    if len(set(orders)) != len(orders):
        raise ValueError("orders must be distinct")
    if mode not in ("auto", "mixed", "path"):
        raise ValueError("mode must be auto, mixed or path")

    # Propagate the largest multiple down the prime edges of the divisor lattice.
    maxima = {m: m for m in orders}
    if mode != "path":
        for m in sorted(orders, reverse=True):
            for p, _ in factorize(m):
                d = m // p
                if d not in maxima:
                    if mode == "mixed":
                        raise ValueError("mixed mode requires a divisor-closed bank")
                    mode = "path"
                    break
                maxima[d] = max(maxima[d], maxima[m])
            if mode == "path":
                break

    width = 0
    mean = Fraction()
    if mode == "path":
        starts = []
        for m in sorted(orders):
            starts.append((m, width))
            phi = euler_phi(m)
            width += phi
            mean += Fraction(phi * 2 ** len(factorize(m)), m)
        return Basis(orders, mode, width, mean, (), tuple(starts), ())

    groups = []
    slots = []
    ids = {}
    for m in sorted(set(maxima.values())):
        ids[m] = len(groups)
        group = [-1] * m
        for r in range(m):
            if maxima[_anchor(m, r)] == m:
                group[r] = len(slots)
                slots.append((m, r))
        groups.append((m, tuple(group)))
    lookup = tuple(sorted((d, ids[m]) for d, m in maxima.items()))
    for d, m in maxima.items():
        phi = euler_phi(d)
        width += phi
        mean += Fraction(phi, m)
    if width != len(slots):
        raise ArithmeticError("residue basis width disagrees with the character count")
    return Basis(orders, "mixed", width, mean, tuple(slots), lookup, tuple(groups))
