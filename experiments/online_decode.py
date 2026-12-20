"""Causal speculative verification with a page-wise summary for an entire query block."""

from dataclasses import dataclass
import math

import numpy as np


class Continuations:
    """The last occurrence of each short, already committed context."""

    def __init__(self, tokens=(), width=8):
        self.width = width
        self.tokens = []
        self.next = {}
        for token in tokens:
            self.push(token)

    def push(self, token):
        n = len(self.tokens)
        for k in range(1, min(n, self.width) + 1):
            self.next[tuple(self.tokens[-k:])] = n
        self.tokens.append(int(token))

    def draft(self, limit):
        n = len(self.tokens)
        for k in range(min(n, self.width), 0, -1):
            pos = self.next.get(tuple(self.tokens[-k:]))
            if pos is not None:
                return [self.tokens[pos + i % (n - pos)] for i in range(limit)]
        return []


def accept(draft, predictions, stops=()):
    """First prediction is for the token following the committed input."""
    if len(predictions) != len(draft) + 1:
        raise ValueError("one verification prediction per input")
    for i, t in enumerate(predictions):
        if t in stops or i == len(draft) or t != draft[i]:
            return list(map(int, predictions[: i + 1]))
    raise RuntimeError("empty verification")


@dataclass
class Fold:
    peak: np.ndarray
    z: np.ndarray
    numerator: np.ndarray

    @classmethod
    def page(cls, scores, values):
        peak = scores.max(axis=-1, keepdims=True)
        w = np.exp(scores - peak)
        return cls(peak, w.sum(axis=-1, keepdims=True), w @ values)

    def merge(self, other):
        m = np.maximum(self.peak, other.peak)
        a, b = np.exp(self.peak - m), np.exp(other.peak - m)
        return Fold(m, a * self.z + b * other.z, a * self.numerator + b * other.numerator)

    def read(self):
        return self.numerator / self.z


def verify_attention(q, k, v, n, fetch, page=512):
    """q[heads,block,width], k and v contain only this proposed block."""
    if (
        q.ndim != 3
        or k.ndim != 2
        or v.ndim != 2
        or not len(k)
        or q.shape[1:] != k.shape
        or len(k) != len(v)
        or n < 0
        or page <= 0
    ):
        raise ValueError("incompatible group")
    heads, b, d = q.shape
    qs = np.asarray(q, dtype=np.float64).reshape(heads * b, d) / math.sqrt(d)
    scores = qs @ np.asarray(k, dtype=np.float64).T
    irow, icol = np.triu_indices(b, 1)
    scores.reshape(heads, b, b)[:, irow, icol] = -np.inf
    state = Fold.page(scores, np.asarray(v, dtype=np.float64))
    for i in range(0, n, page):
        stop = min(n, i + page)
        x, y = fetch(i, stop)
        if x.shape != (stop - i, d) or y.shape != (stop - i, v.shape[1]):
            raise ValueError("invalid fetch")
        p = Fold.page(qs @ np.asarray(x, dtype=np.float64).T, np.asarray(y, dtype=np.float64))
        state = state.merge(p)
    return state.read().reshape(heads, b, -1)


class Rolling:
    """Keep a fixed front, a recent ring, and a uniform reservoir of displaced rows."""

    def __init__(self, shape, horizon, seed):
        if horizon < 1 or len(shape) != 4 or shape[2] != 2:
            raise ValueError("positive horizon and (layers,groups,2,width) required")
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        m = math.isqrt(horizon - 1) + 1
        self.front = 16
        self.recent = 2 * m
        self.slots = 4 * m
        self.base = self.front + self.recent
        self.capacity = self.base + self.slots
        self.n = 0
        self.moves = 0
        self.data = np.empty((*shape[:3], self.capacity, shape[-1]), dtype=np.float16)

    @property
    def size(self):
        return min(self.n, self.capacity)

    def push(self, row):
        if self.n >= self.horizon or row.shape != self.data.shape[:3] + self.data.shape[-1:]:
            raise ValueError("horizon or shape")
        if self.n < self.base:
            dest = self.n
        else:
            dest = self.front + (self.n - self.front) % self.recent
            old = self.n - self.base + 1
            chosen = old - 1 if old <= self.slots else int(self.rng.integers(old))
            if chosen < self.slots:
                self.data[..., self.base + chosen, :] = self.data[..., dest, :]
                self.moves += 1
        self.data[..., dest, :] = row
        self.n += 1

    def load(self, history):
        """Select the initial rows by replaying exactly the same replacement decisions."""
        if (
            self.n
            or history.shape[:3] + history.shape[-1:] != self.data.shape[:3] + self.data.shape[-1:]
            or history.shape[-2] > self.horizon
        ):
            raise ValueError("wrong initial history")
        n = history.shape[-2]
        ids = np.arange(min(self.capacity, n))
        for t in range(self.base, n):
            dest = self.front + (t - self.front) % self.recent
            old = t - self.base + 1
            chosen = old - 1 if old <= self.slots else int(self.rng.integers(old))
            if chosen < self.slots:
                ids[self.base + chosen] = ids[dest]
            ids[dest] = t
        self.n = n
        for i in range(len(history)):
            self.data[i, :, :, : self.size, :] = np.take(history[i], ids, axis=2)

    def read(self, i, q, tail):
        """Read all four compressed groups, shared across concurrent query heads."""
        history = self.data[i, :, :, : self.size, :].astype(np.float64)
        pair = np.concatenate((history, tail), axis=2)
        query = q.astype(np.float64).reshape(len(pair), -1, pair.shape[-1]) / math.sqrt(pair.shape[-1])
        scores = query @ pair[:, 0].transpose(0, 2, 1)
        if self.n > self.capacity:
            scores[:, :, self.base : self.capacity] += math.log((self.n - self.base) / self.slots)
        w = np.exp(scores - scores.max(axis=2, keepdims=True))
        return ((w / w.sum(axis=2, keepdims=True)) @ pair[:, 1]).reshape(q.shape)
