"""Decode a contiguous causal prefix under a nonnegative linear distance penalty."""

from dataclasses import dataclass
import math

import numpy as np

FRONT = 16
SEED = 32
MAX_N = 1 << 22
LIMIT = 4096


def matrix(x):
    a = np.asarray(x)
    if a.dtype not in (np.float16, np.float32) or a.ndim != 2 or a.shape[1] not in (64, 128):
        raise ValueError("expected 64 or 128 FP16/FP32 channels")
    if not 0 < len(a) <= MAX_N or not np.max(np.abs(a)) <= LIMIT:
        raise ValueError("invalid size or component")
    return a.astype(np.float64)


def radius(a):
    return float(np.sqrt(np.max(np.einsum("ij,ij->i", a, a)))) * (1 + 1e-12) + 1e-12


@dataclass(frozen=True)
class Index:
    n: int
    center: np.ndarray
    cap: float

    @classmethod
    def build(cls, keys):
        k = matrix(keys)
        center = k[FRONT : FRONT + SEED].mean(0) if len(k) >= FRONT + SEED else np.zeros(k.shape[1])
        center.flags.writeable = False
        return cls(len(k), center, radius(k[FRONT:] - center) if len(k) > FRONT else 0.0)

    def extend(self, keys):
        k = matrix(keys)
        if k.shape[1] != len(self.center) or self.n + len(k) > MAX_N:
            raise ValueError("incompatible extension")
        return Index(self.n + len(k), self.center, max(self.cap, radius(k - self.center)))

    @property
    def nbytes(self):
        return self.center.nbytes + 16


def bias(ids, slope):
    # BLOOM stores the positional term in float32. Construct only the requested entries.
    return (ids.astype(np.float32) * np.float32(slope)).astype(np.float64)


def decode(index, query, slope, denominator, fetch):
    """fetch(start, stop) returns matching immutable K,V rows. The query has no dense cache handle."""
    n = index.n
    if type(denominator) is not int or not 2 <= denominator <= 10**6:
        raise ValueError("invalid reciprocal budget")
    if not 0 <= slope <= 1 or float(np.float32(slope)) != slope:
        raise ValueError("expected a float32 slope in [0,1]")
    if np.shape(query) != index.center.shape:
        raise ValueError("wrong width")
    q = matrix(query[None, :])[0] / math.sqrt(len(query))
    coeff = radius(q[None, :]) * index.cap
    parts = []

    def load(a, b):
        if a == b:
            return
        k, v = fetch(a, b)
        if k.shape != v.shape or k.shape != (b - a, len(q)):
            raise ValueError("invalid gather")
        z = (matrix(k) - index.center) @ q + bias(np.arange(a, b), slope)
        parts.append((z, matrix(v)))

    front = min(n, FRONT)
    start = max(front, n - SEED)
    load(0, front)
    load(start, n)
    peak = max(float(z.max()) for z, _ in parts)
    # A ceiling on the mass in units of the largest retained exponential.
    # Round the geometric factor up to 2^h and use ln(2) < 0.694.
    # The positional term rounds by at most 2^-23 times the largest position bias.
    pad = n * slope * 2**-23 + 1e-4
    h = (n - 1).bit_length()
    if slope:
        h = min(h, math.ceil(1 / slope).bit_length())
    need = (denominator - 1).bit_length()
    slack = coeff + (n - 1) * slope + pad - peak
    if start == front:
        w = n - front
    elif slope:
        w = min(n - front, max(SEED, math.ceil((slack + 0.694 * (h + need)) / slope)))
    else:
        w = SEED if slack + 0.694 * (h + need) <= 0 else n - front
    if n - w > front:
        power = min(900, math.floor((w * slope - slack) / 0.694) - h)
        if power < need:
            w = n - front
    load(n - w, start)
    skip = n - w - front
    extra = math.ldexp(1.0, -power) if skip else 0.0
    shift = max(float(z.max()) for z, _ in parts)
    # Increasing the shift can only increase this conservative mass allowance relative to the true tail.
    weights = [np.exp(z - shift) for z, _ in parts]
    mass = sum(w.sum() for w in weights)
    out = sum(w @ v for w, (_, v) in zip(weights, parts)) / (mass + extra)
    return out, dict(rows=n - skip, window=w, extra=extra, shift=shift, bound=extra / (mass + extra))
