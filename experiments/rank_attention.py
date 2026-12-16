"""Point location and geometric rank summaries for dot-product attention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def rational(x):
    if isinstance(x, (float, np.floating)):
        return Fraction.from_float(float(x))
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    if isinstance(x, Fraction):
        return Fraction(int(x.numerator), int(x.denominator))
    raise TypeError("expected a real integer, binary float or fraction")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def blocks(n, denominator):
    if type(n) is not int or n < 1 or type(denominator) is not int or denominator < 2:
        raise ValueError("positive size and integer denominator at least two required")
    left = 0
    while left < n:
        right = min(n, left + max(1, left // (denominator - 1)))
        yield left, right
        left = right


class Locator:
    """Each witness is interior. On a boundary either adjacent weak ordering is usable."""

    def __init__(self, forms, limit):
        dim = len(forms[0])
        if limit < 2:
            raise ValueError("cell budget exceeded")
        self.child = None
        self.routes = []
        self.planes = 0
        if dim == 1:
            self.witnesses = [(Fraction(-1),), (Fraction(1),)]
            return
        if len(forms) ** 2 > limit * 4:
            raise ValueError("pair budget exceeded")
        planes = set()
        lower = set()
        for i, f in enumerate(forms):
            for g in forms[:i]:
                if f[-1] == g[-1]:
                    lower.update((f[:-1], g[:-1]))
                else:
                    planes.add(tuple((b - a) / (f[-1] - g[-1]) for a, b in zip(f[:-1], g[:-1], strict=True)))
        self.child = Locator(sorted(lower | planes) or [(Fraction(0),) * (dim - 1)], limit)
        total = (len(planes) + 1) * len(self.child.witnesses)
        if total > limit:
            raise ValueError("cell budget exceeded")
        self.planes = self.child.planes + len(planes) * len(self.child.witnesses)
        self.witnesses = []
        for witness in self.child.witnesses:
            order = sorted(planes, key=lambda a: dot(a, witness))
            cuts = [dot(a, witness) for a in order]
            if len(set(cuts)) != len(cuts):
                raise ArithmeticError("witness on a crossing")
            self.routes.append((len(self.witnesses), order))
            samples = (
                [Fraction(0)]
                if not cuts
                else [cuts[0] - 1] + [(a + b) / 2 for a, b in zip(cuts, cuts[1:])] + [cuts[-1] + 1]
            )
            self.witnesses.extend(witness + (t,) for t in samples)
        self.child.witnesses = []

    def locate(self, q):
        if self.child is None:
            return int(q[0] >= 0), 0
        cell, reads = self.child.locate(q[:-1])
        base, order = self.routes[cell]
        l, r = 0, len(order)
        while l < r:
            mid = (l + r) // 2
            reads += 1
            if q[-1] >= dot(order[mid], q[:-1]):
                l = mid + 1
            else:
                r = mid
        return base + l, reads


@dataclass(frozen=True)
class Record:
    first: tuple
    last: tuple
    count: int
    total: np.ndarray


def weight(diff):
    return 0.0 if diff < -750 else math.exp(float(diff))


class RankIndex:
    """Rebuild on changes to the keys or values. Temperature is absorbed into q."""

    def __init__(self, keys, values, denominator=10, *, max_cells=100000, max_records=2000000):
        forms = [tuple(map(rational, row)) for row in keys]
        values = np.asarray(values, dtype=np.float64)
        if not forms or not forms[0] or any(len(f) != len(forms[0]) for f in forms):
            raise ValueError("invalid keys")
        if values.ndim != 2 or len(values) != len(forms) or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError("invalid values")
        self.dimension = len(forms[0])
        self.denominator = denominator
        bins = tuple(blocks(len(forms), denominator))
        self.locator = Locator(forms, max_cells)
        if len(self.locator.witnesses) * len(bins) > max_records:
            raise ValueError("record budget exceeded")
        self.cells = []
        for q in self.locator.witnesses:
            order = sorted(range(len(forms)), key=lambda i: dot(forms[i], q), reverse=True)
            records = []
            for l, r in bins:
                total = values[order[l:r]].sum(0)
                if not np.isfinite(total).all():
                    raise ArithmeticError("value sum overflow")
                records.append(Record(forms[order[l]], forms[order[r - 1]], r - l, total))
            self.cells.append(tuple(records))
        self.locator.witnesses = []
        self.record_count = len(self.cells) * len(bins)

    def lookup(self, q):
        if len(q) != self.dimension:
            raise ValueError("invalid query width")
        cell, cuts = self.locator.locate(q)
        return self.cells[cell], cuts

    def query(self, query):
        return readout((self,), query, self.denominator)


def readout(indices, query, denominator):
    q = tuple(map(rational, query))
    runs = [index.lookup(q) for index in indices]
    if not runs:
        raise ValueError("empty history")
    # A shared shift keeps the different runs on the same mass scale.
    peak = max(dot(records[0].first, q) for records, _ in runs)
    lower = upper = 0.0
    output = np.zeros_like(runs[0][0][0].total)
    for records, _ in runs:
        previous = peak
        for item in records:
            top, bot = dot(item.first, q), dot(item.last, q)
            if not previous >= top >= bot:
                raise ArithmeticError("out of order")
            previous = bot
            a, b = weight(bot - peak), weight(top - peak)
            lower += item.count * a
            upper += item.count * b
            output += item.total * a
    radius = (upper - lower) / upper
    if not 0 <= radius <= 1 / denominator + 1e-12 or not np.isfinite(output).all():
        raise ArithmeticError("envelope failure")
    return output / upper, dict(cuts=sum(c for _, c in runs), records=sum(len(r) for r, _ in runs), radius=radius)


class RankStream:
    """Append-only history. A carry rebuilds one run from its raw rows."""

    def __init__(self, denominator=10, *, max_cells=100000, max_records=2000000):
        self.denominator = denominator
        self.limits = dict(max_cells=max_cells, max_records=max_records)
        self.runs = {}
        self.raw = {}
        self.n = 0
        self.rebuilt = 0

    def append(self, key, value):
        row = tuple(map(rational, key))
        v = np.asarray(value, dtype=np.float64)
        if v.ndim != 1 or (self.n and (len(row), len(v)) != self.widths):
            raise ValueError("inconsistent row shape")
        width = 1
        while width in self.runs:
            width *= 2
        # Construct before replacing the old runs so a budget failure is atomic.
        merging = [size for size in self.runs if size < width]
        keys = [row]
        values = v[None, :].copy()
        for size in sorted(merging):
            old_k, old_v = self.raw[size]
            keys = old_k + keys
            values = np.concatenate((old_v, values))
        index = RankIndex(keys, values, self.denominator, **self.limits)
        for size in merging:
            del self.runs[size], self.raw[size]
        self.runs[width] = index
        self.raw[width] = (keys, values)
        self.widths = (len(row), len(v))
        self.n += 1
        self.rebuilt += width
        return width

    def query(self, query):
        return readout(self.runs.values(), query, self.denominator)
