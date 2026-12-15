"""Rational streaming of per-class mass and value moments for a positive positional kernel."""

from fractions import Fraction
from itertools import product
from math import prod

from arithscope.arith import euler_phi, factorize, kernel
from experiments.integer_basis import compile_basis


def _exact(x):
    if type(x) not in (int, Fraction):
        raise ValueError("an integer or Fraction is required")
    return Fraction(x)


def _positive(coefficients):
    powers = {}
    for m in coefficients:
        for p, a in factorize(m):
            powers[p] = max(powers.get(p, 0), a)
    factors = [[p**i for i in range(a + 1)] for p, a in powers.items()]
    for choice in product(*factors):
        g = prod(choice)
        if sum(c * kernel(m, g) for m, c in coefficients.items()) <= 0:
            return False
    return True


class MomentAttention:
    """Scalar values with per-class content weights. Supply a proven relative bound for the target."""

    def __init__(self, coefficients, *, classes=1, relative_bound=0):
        if type(classes) is not int or classes < 1:
            raise ValueError("expected a positive number of classes")
        self.basis = compile_basis(tuple(coefficients))
        self._weights = tuple((m, _exact(c) / euler_phi(m)) for m, c in coefficients.items())
        if not _positive(coefficients):
            raise ValueError("nonpositive positional kernel")
        self._error = _exact(relative_bound)
        if not 0 <= self._error < 1:
            raise ValueError("relative bound must lie in [0, 1)")
        self._mass = [[0] * self.basis.width for _ in range(classes)]
        self._value = [[0] * self.basis.width for _ in range(classes)]

    def append(self, position, value, *, label=0, mass=1):
        if type(label) is not int or not 0 <= label < len(self._mass):
            raise ValueError("unknown label")
        mass, value = _exact(mass), _exact(value)
        if mass < 0 or abs(value) > 1:
            raise ValueError("negative mass or unbounded value")
        for i, inc in self.basis.encode(position):
            self._mass[label][i] += inc * mass
            self._value[label][i] += inc * mass * value

    def snapshot(self):
        return tuple(tuple(row) for row in self._mass + self._value)

    def read(self, position, content=None, *, shrink=True):
        weights = [1] * len(self._mass) if content is None else list(map(_exact, content))
        if len(weights) != len(self._mass) or any(w < 0 for w in weights):
            raise ValueError("expected a nonnegative weight for each class")
        row = [Fraction()] * self.basis.width
        for m, scale in self._weights:
            for i, coefficient in self.basis.decode(m, position):
                row[i] += scale * coefficient

        def total(table):
            return sum(w * sum(a * b for a, b in zip(row, counters, strict=True))
                       for w, counters in zip(weights, table, strict=True))

        denominator = total(self._mass)
        if denominator <= 0:
            raise ValueError("empty query or nonpositive kernel mass")
        factor = 1 - self._error**2 if shrink else 1
        return factor * total(self._value) / denominator
