"""Exact class reweighting with a supplied multiplicative uncertainty interval."""
from fractions import Fraction as Q

from experiments.moment_attention import MomentAttention, _exact


def radius(error, delta):
    e, d = _exact(error), _exact(delta)
    if not 0 <= e < 1 or not 0 <= d < 1:
        raise ValueError("error and uncertainty must be in [0,1)")
    return (e + d) / (1 + e*d)


class RobustMoments:
    """The caller certifies |G/F - 1| ≤ error and the per-class score intervals."""

    def __init__(self, coefficients, error, classes):
        self.error = radius(error, 0)
        self.state = MomentAttention(coefficients, classes=classes)

    def append(self, position, value, *, label=0, mass=1):
        self.state.append(position, value, label=label, mass=mass)

    def read(self, position, intervals):
        centers, delta = [], Q()
        for left, right in intervals:
            lo, hi = _exact(left), _exact(right)
            if not 0 < lo <= hi:
                raise ValueError("expected 0 < lower ≤ upper")
            centers.append((lo + hi) / 2)
            delta = max(delta, (hi - lo) / (hi + lo))
        bound = radius(self.error, delta)
        z = self.state.read(position, centers, shrink=False)
        return (1 - bound**2) * z, bound
