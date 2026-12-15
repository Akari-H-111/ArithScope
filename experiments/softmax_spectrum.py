"""Exact balanced CRT approximation and a numerical spectrum for positive gains."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from math import comb, prod
from typing import Mapping, Sequence

from arithscope.arith import factorize, kernel, lcm

Rational = int | Fraction


def _fraction(x: Rational) -> Fraction:
    if type(x) not in (int, Fraction):
        raise TypeError("use integer or Fraction inputs")
    return Fraction(x)


def _decimal(x: Rational) -> Decimal:
    r = _fraction(x)
    return Decimal(r.numerator) / Decimal(r.denominator)


@dataclass(frozen=True)
class Extremizer:
    low: int
    high: int
    base_low_probability: Decimal
    base_high_probability: Decimal
    error: Decimal


def normalized_extremizer(ratios: Mapping[int, Rational | Decimal], precision: int = 64) -> Extremizer:
    """Sharp output error for unit-bounded values. Signs at the two indices are −1,+1."""
    if not ratios or any(isinstance(r, Decimal) and not r.is_finite() for r in ratios.values()):
        raise ValueError("ratios must be positive and finite")
    exact = {k: Fraction(r) if isinstance(r, Decimal) else _fraction(r) for k, r in ratios.items()}
    if any(r <= 0 for r in exact.values()):
        raise ValueError("ratios must be positive and finite")
    low = min(exact, key=exact.__getitem__)
    high = max(exact, key=exact.__getitem__)
    with localcontext() as ctx:
        ctx.prec = precision
        # Subtract before rounding, including when Decimal and Fraction inputs mix.
        gap = _decimal(exact[high] / exact[low] - 1)
        root = (1 + gap).sqrt()
        return Extremizer(low, high, root / (root + 1), 1 / (root + 1), 2 * gap / (root + 1) ** 2)


def _distinct_primes(primes: tuple[int, ...]) -> bool:
    return all(type(p) is int and p >= 2 and factorize(p) == ((p, 1),) for p in primes) and len(set(primes)) == len(
        primes
    )


def _elementary(values: Sequence[Rational], degree: int) -> list[Rational]:
    sums = [1] + [0] * degree
    for x in values:
        for k in range(degree, 0, -1):
            sums[k] += x * sums[k - 1]
    return sums


@dataclass(frozen=True)
class BalancedApproximation:
    primes: tuple[int, ...]
    factor: Fraction
    coefficients: tuple[Fraction, ...]  # binomial(k,j) basis
    error: Fraction
    dual: tuple[tuple[int, Fraction], ...]

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def width(self) -> int:
        return sum(_elementary([p - 1 for p in self.primes], self.degree))

    def evaluate(self, matches: int) -> Fraction:
        return sum((_fraction(c) * comb(matches, j) for j, c in enumerate(self.coefficients)), Fraction())

    def ratios(self) -> dict[int, Fraction]:
        factor = _fraction(self.factor)
        return {k: self.evaluate(k) / factor**k for k in range(len(self.primes) + 1)}

    def ramanujan(self) -> dict[int, Fraction]:
        """Expand each match as (1+(p−1)K_p)/p and combine coprime orders."""
        out = {}
        for size in range(self.degree + 1):
            for subset in combinations(self.primes, size):
                rest = [Fraction(1, p) for p in self.primes if p not in subset]
                weights = _elementary(rest, self.degree - size)
                c = sum(w * a for w, a in zip(weights, self.coefficients[size:], strict=True))
                out[prod(subset)] = c * prod(Fraction(p - 1, p) for p in subset)
        return out

    def verify(self) -> bool:
        """Check the primal and dual identities over Q without solving again."""
        if any(type(group) is not tuple for group in (self.primes, self.coefficients, self.dual)):
            return False
        if any(type(v) not in (int, Fraction) for v in (self.factor, self.error, *self.coefficients)):
            return False
        n = len(self.primes)
        if not _distinct_primes(self.primes) or not 0 <= self.degree <= n:
            return False
        if not 0 <= self.error < 1 or self.factor <= 0:
            return False
        for pair in self.dual:
            if type(pair) is not tuple or len(pair) != 2:
                return False
            k, weight = pair
            if type(k) is not int or not 0 <= k <= n or type(weight) not in (int, Fraction):
                return False
        if len({k for k, _ in self.dual}) != len(self.dual):
            return False
        if max(abs(r - 1) for r in self.ratios().values()) != self.error:
            return False
        if sum(abs(w) for _, w in self.dual) > 1 or sum(w for _, w in self.dual) != self.error:
            return False
        factor = _fraction(self.factor)
        return all(sum(w * comb(k, j) / factor**k for k, w in self.dual) == 0 for j in range(self.degree + 1))


def balanced_minimax(primes: Sequence[int], degree: int, factor: Rational) -> BalancedApproximation:
    """Minimize max_k |P(k)/factor**k − 1| for k=0,…,n and deg P ≤ degree."""
    primes = tuple(primes)
    n = len(primes)
    if type(degree) is not int or not 0 <= degree <= n:
        raise ValueError("invalid degree")
    if not _distinct_primes(primes):
        raise ValueError("expected distinct primes")
    a = _fraction(factor)
    if a <= 0:
        raise ValueError("factor must be positive")
    if degree == n or a == 1:
        return BalancedApproximation(primes, a, tuple((a - 1) ** j for j in range(degree + 1)), Fraction(), ())

    targets = [a**k for k in range(n + 1)]
    error, dual = Fraction(), ()
    for knots in combinations(range(n + 1), degree + 2):
        weights = [targets[k] / prod(k - i for i in knots if i != k) for k in knots]
        total = sum(weights)
        norm = sum(map(abs, weights))
        if abs(total) > norm * error:
            error = abs(total) / norm
            sign = 1 if total > 0 else -1
            dual = tuple((k, sign * w / norm) for k, w in zip(knots, weights, strict=True))

    # Interpolate at d+1 active knots, then take differences at 0 for the binomial basis.
    points = {k: targets[k] * (1 - error if w > 0 else 1 + error) for k, w in dual[:-1]}
    row = [
        sum(y * prod(Fraction(t - i, k - i) for i in points if i != k) for k, y in points.items())
        for t in range(degree + 1)
    ]
    coefficients = []
    while row:
        coefficients.append(row[0])
        row = [y - x for x, y in zip(row, row[1:])]
    result = BalancedApproximation(primes, a, tuple(coefficients), error, dual)
    if not result.verify():
        raise ArithmeticError("invalid minimax certificate")
    return result


@dataclass(frozen=True)
class Spectrum:
    period: int
    additive_rank: int  # unshifted sum of the active K_m
    target: dict[int, Decimal]  # class gcd(offset, period)
    mass: dict[int, Decimal]  # total Fourier mass by order
    precision: int

    def ratios(self, orders: Sequence[int]) -> dict[int, Decimal]:
        if (
            any(type(m) is not int for m in orders)
            or len(set(orders)) != len(orders)
            or not set(orders) <= self.mass.keys()
        ):
            raise ValueError("select distinct divisors of the period")
        with localcontext() as ctx:
            ctx.prec = self.precision
            ratios = {
                t: sum(self.mass[m] * _decimal(kernel(m, t)) for m in orders) / target
                for t, target in self.target.items()
            }
            if len(orders) == len(self.mass):
                tolerance = Decimal(1).scaleb(-max(1, self.precision // 2))
                if any(abs(v - 1) > tolerance for v in ratios.values()):
                    raise ArithmeticError("full reconstruction lost precision, increase precision")
            return ratios


def positive_spectrum(rates: Mapping[int, Rational], precision: int = 64) -> Spectrum:
    """Mass by order of exp(sum_m rates[m] (K_m−1)). The active period equals its exact rank."""
    if any(type(m) is not int or m < 1 or _fraction(r) < 0 for m, r in rates.items()):
        raise ValueError("expected positive orders and nonnegative rates")
    active = {m: _fraction(r) for m, r in rates.items() if r}
    period = lcm(active)
    powers = {}
    for m in active:
        for p, e in factorize(m):
            powers[p] = max(e, powers.get(p, 0))
    phi = {1: 1}
    for p, e in powers.items():
        previous = tuple(phi.items())
        for i in range(e):
            phi.update({d * p ** (i + 1): v * (p - 1) * p**i for d, v in previous})
    ds = sorted(phi)
    with localcontext() as ctx:
        ctx.prec = precision
        targets = {t: _decimal(sum(r * (kernel(m, t) - 1) for m, r in active.items())).exp() for t in ds}
        if not all(targets.values()):
            raise ArithmeticError("underflow in exponential target")
        if min(targets.values()).adjusted() <= -precision:
            raise ArithmeticError("target too small for stable spectral reconstruction, increase precision")
        # Count offsets in each gcd class, then subtract masses of proper subgroups.
        mass = {}
        for m in ds:
            cumulative = sum(phi[period // t] * v for t, v in targets.items() if t % m == 0) * m / period
            mass[m] = cumulative - sum(v for d, v in mass.items() if m % d == 0)
            if mass[m] <= 0:
                raise ArithmeticError("nonpositive spectral mass at this precision")
        return Spectrum(period, sum(phi[m] for m in active), targets, mass, precision)
