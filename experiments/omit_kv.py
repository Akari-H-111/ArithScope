"""Grouped attention. The planner sees a high plane and two one-shot gather callbacks."""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

import numpy as np

GRID = 4096
SCALE = 1 << 44
ROOT = isqrt((1 << 62) // 32768)
LIMIT = 34 * GRID


@lru_cache(maxsize=1)
def exp_tables():
    # 1-h <= exp(-h) <= 1/(1+h). Round outward with twelve guard bits.
    u = l = SCALE << 12
    lo, hi = [], []
    for _ in range(LIMIT + 1):
        lo.append(l >> 12)
        hi.append((u + 4095) >> 12)
        l = l * (GRID - 1) // GRID
        u = (u * GRID + GRID) // (GRID + 1)
    lo[-1] = 0
    return np.array(lo, dtype=np.int64), np.array(hi, dtype=np.int64)


def pack(k, bits):
    if bits not in (8, 12, 16) or k.dtype != np.float16 or k.ndim != 2 or k.shape[1] != 128:
        raise ValueError("invalid layout")
    if not np.isfinite(k).all() or np.max(np.abs(k)) > 512:
        raise ValueError("key outside validated range")
    raw = np.ascontiguousarray(k).view(np.uint16)
    first = (raw >> 8).astype(np.uint8)
    if bits == 8:
        return first, raw.astype(np.uint8)
    if bits == 16:
        return raw.view(np.uint8), np.empty((len(k), 0), np.uint8)
    byte = raw.astype(np.uint8)
    mid = (byte[:, ::2] & 240) | (byte[:, 1::2] >> 4)
    low = ((byte[:, ::2] & 15) << 4) | (byte[:, 1::2] & 15)
    return np.column_stack((first, mid)), low


def endpoints(plane):
    if plane.ndim != 2 or plane.dtype != np.uint8 or plane.shape[1] not in (128, 192, 256):
        raise ValueError("invalid high plane")
    if plane.shape[1] == 256:
        x = np.ascontiguousarray(plane).view(np.float16)
        return x, x
    words = plane[:, :128].astype(np.uint16) << 8
    mask = 255
    if plane.shape[1] == 192:
        extra = plane[:, 128:]
        words[:, ::2] |= extra & 240
        words[:, 1::2] |= (extra & 15) << 4
        mask = 15
    x, y = words.view(np.float16), (words | mask).view(np.float16)
    return np.maximum(-512.0, np.minimum(x, y)), np.minimum(512.0, np.maximum(x, y))


def recover(plane, low):
    words = plane[:, :128].astype(np.uint16) << 8
    if plane.shape[1] == 128:
        words |= low
    else:
        extra = plane[:, 128:]
        words[:, ::2] |= (extra & 240) | (low >> 4)
        words[:, 1::2] |= ((extra & 15) << 4) | (low & 15)
    return words.view(np.float16)


def _dot(q, k):
    # FP16 coordinates in units 2^-24. Each limb dot is an exact integer below 2^53.
    def limbs(x):
        z = x.astype(np.float64) * (1 << 24)
        a = np.floor(z / 65536)
        return a, z - a * 65536

    a, b = limbs(q)
    c, d = limbs(k)
    top = (a @ c.T).astype(np.int64)
    mid = (a @ d.T + b @ c.T).astype(np.int64)
    bot = (b @ d.T).astype(np.int64)
    return top + (((mid << 16) + bot) >> 32)


def scores(q, x, y):
    if x is y:
        low = high = _dot(q, x)
        pad = 1
    else:
        pos, neg = np.maximum(q, 0), np.minimum(q, 0)
        low = _dot(pos, x) + _dot(neg, y)
        high = _dot(pos, y) + _dot(neg, x)
        pad = 2
    high = high + pad
    # GRID / (2^16 sqrt(128)) = 1/sqrt(32768).
    return (
        (low * (ROOT + (low < 0).astype(np.int64))) >> 31,
        ((high * (ROOT + (high > 0).astype(np.int64))) >> 31) + 1,
    )


def masses(low, high):
    shift = high.max(axis=1, keepdims=True)
    a, b = exp_tables()
    return a[np.minimum(shift - low, LIMIT)], b[np.minimum(shift - high, LIMIT)], shift


def retain(cost, capacity):
    if np.any(capacity < 0):
        raise ArithmeticError("negative capacity")
    rank = np.argsort(cost, axis=1, kind="stable")
    prefix = np.take_along_axis(cost, rank, axis=1).cumsum(1)
    keep = np.zeros(cost.shape[1], dtype=bool)
    keep[rank[prefix > capacity[:, None]]] = True
    return np.flatnonzero(keep)


@dataclass
class Decision:
    keys: np.ndarray
    values: np.ndarray
    output: np.ndarray
    upper: np.ndarray
    refined: np.ndarray
    dropped: np.ndarray


def norm_codes(v):
    """Compute exact ceilings relative to the maximum Euclidean row norm."""
    if v.dtype != np.float16 or v.ndim != 2 or v.shape[1] != 128 or not len(v) or not np.isfinite(v).all():
        raise ValueError("invalid values")
    # Each scaled square fits 80 bits. Accumulate two limbs before the row reduction.
    units = np.abs(v.astype(float)) * (1 << 24)
    square = units * units
    high = np.floor(square / (1 << 40))
    low = square - high * (1 << 40)
    sums = [(int(a) << 40) + int(b) for a, b in zip(high.sum(1), low.sum(1))]
    cap = max(sums)
    if not cap:
        return np.zeros(len(v), dtype=np.uint8), 0
    return np.array([1 + isqrt((x * 255**2 - 1) // cap) if x else 0 for x in sums], dtype=np.uint8), cap


def attend(q, plane, fetch_low, fetch_v, denominator, codes=None):
    """Use matching planes and, if supplied, immutable V ceilings from norm_codes.

    Both gathers must return the requested rows in order from the same static snapshot.
    """
    n = len(plane)
    if not 1 <= n <= 16384 or denominator not in (10, 100):
        raise ValueError("unsupported size or tolerance")
    if (
        q.dtype != np.float16
        or q.ndim != 2
        or q.shape[1] != 128
        or not len(q)
        or not np.isfinite(q).all()
        or np.max(np.abs(q)) > 128
    ):
        raise ValueError("invalid queries")
    x, y = endpoints(plane)
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and (x <= y).all()
        and np.max(np.abs(x)) <= 512
        and np.max(np.abs(y)) <= 512
    ):
        raise ValueError("invalid summary")
    lo, hi = scores(q, x, y)
    if plane.shape[1] == 256:
        ids = np.arange(n)
        keys = x
    else:
        a, b, old_shift = masses(lo, hi)
        old_a, old_b = a, b
        # Sort by the full price, but divide the budget first to avoid int64 prefix overflow.
        price = b * (denominator - 1) + a
        ids = retain((price + denominator - 1) // denominator, np.maximum(0, a.sum(1) // denominator - 1))
        if not len(ids):
            raise ArithmeticError("empty refinement")
        tail = fetch_low(ids)
        if tail.shape != (len(ids), 256-plane.shape[1]) or tail.dtype != np.uint8:
            raise ValueError("invalid low plane")
        keys = recover(plane[ids], tail)
        if not np.isfinite(keys).all() or np.max(np.abs(keys)) > 512:
            raise ValueError("invalid refinement")
        lo[:, ids], hi[:, ids] = scores(q, keys, keys)
    a, b, shift = masses(lo, hi)
    unread = np.ones(n, dtype=bool)
    unread[ids] = False
    upper = b[:, unread].sum(1)
    refined = a[:, ids].sum(1)
    # Refinement can change the common shift and introduce new integer rounding.
    capacity = refined // denominator - (upper - upper // denominator)
    if np.any(capacity < 0):
        if plane.shape[1] == 256:
            raise ArithmeticError("invalid dense budget")
        failed = capacity < 0
        shift[failed] = old_shift[failed]
        a[failed] = old_a[failed]
        b[failed] = old_b[failed]
        upper = b[:, unread].sum(1)
        refined = a[:, ids].sum(1)
        capacity = refined // denominator - (upper - upper // denominator)
    if np.any(capacity < 0) or np.any(refined <= 0):
        raise ArithmeticError("no positive certified mass")
    prices = b[:, ids]
    if codes is not None:
        if codes.dtype != np.uint8 or codes.shape != (n,):
            raise ValueError("invalid norm metadata")
        prices = (prices * codes[ids] + 254) // 255
    vi = retain(prices, capacity)
    dropped = prices.sum(1) - prices[:, vi].sum(1)
    if np.any(dropped + upper > (refined + upper) // denominator):
        raise ArithmeticError("certificate")
    values = fetch_v(ids[vi])
    if values.shape != (len(vi), 128) or values.dtype != np.float16 or not np.isfinite(values).all():
        raise ValueError("invalid values")
    w = np.exp(q.astype(float) @ keys.astype(float).T / np.sqrt(128) - shift / GRID)
    out = (w[:, vi] @ values.astype(float)) / (w.sum(1) + upper / SCALE)[:, None]
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite output")
    return Decision(ids, ids[vi], out, upper, refined, dropped)
