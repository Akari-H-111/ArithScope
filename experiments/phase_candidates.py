"""Scheduled, original-query attention on a causal cache. Keys already include RoPE."""

import math
import numpy as np
from experiments.certified_tail import matrix, radius


def rotate(q, delta):
    phase = delta * 1e6 ** (-np.arange(64) / 64)
    a, b = np.split(q, 2, axis=-1)
    return np.concatenate((a * np.cos(phase) - b * np.sin(phase), a * np.sin(phase) + b * np.cos(phase)), axis=-1)


class Schedule:
    """Top candidates for a fixed series of future probe positions. No future queries."""

    def __init__(self, first_keys, first_queries, targets, limit, tilt=2.0, rotated=True):
        k = matrix(first_keys)
        a = matrix(first_queries) / math.sqrt(128)
        if (
            k.shape[1] != 128
            or a.shape[1] != 128
            or not targets
            or list(targets) != sorted(set(targets))
            or targets[0] <= len(k)
            or targets[-1] > 2**22
            or not 1 <= limit < len(k)
            or not 0 <= tilt <= 10
        ):
            raise ValueError("invalid schedule")
        self.center = k.mean(0)
        self.limit = limit
        self.tilt = tilt
        self.targets = tuple(targets)
        self.directions = np.stack([rotate(a, t - len(k)) if rotated else a for t in targets])
        h = len(a)
        self.scores = np.full((len(targets), h, limit), -np.inf)
        self.ids = np.zeros(self.scores.shape, np.uint32)
        self.ceilings = np.full((len(targets), h), -np.inf)
        self.cap = 0.0
        self.n = self.cursor = self.products = 0
        self.append(first_keys)

    @property
    def nbytes(self):
        return (
            sum(a.nbytes for a in (self.center, self.directions, self.scores, self.ids, self.ceilings))
            + 8 * len(self.targets)
            + 48
        )

    @property
    def read_bytes(self):
        return self.center.nbytes + len(self.directions[0]) * (128 * 8 + 4 * self.limit + 8) + 56

    def append(self, keys):
        if self.cursor >= len(self.targets) or self.n + len(keys) > self.targets[self.cursor]:
            raise ValueError("crossed a query boundary")
        x = matrix(keys) - self.center
        self.cap = max(self.cap, radius(x))
        for i in range(self.cursor, len(self.targets)):
            g = self.directions[i] @ x.T + self.tilt * np.linalg.norm(x, axis=1)
            self.products += g.size
            joined = np.concatenate((self.scores[i], g), axis=1)
            ids = np.arange(self.n, self.n + len(x), dtype=np.uint32)
            all_ids = np.concatenate((self.ids[i], np.broadcast_to(ids, g.shape)), axis=1)
            order = np.argpartition(-joined, self.limit, axis=1)
            top = order[:, : self.limit]
            rejected = np.take_along_axis(joined, order[:, self.limit : self.limit + 1], axis=1).ravel()
            self.ceilings[i] = np.maximum(self.ceilings[i], rejected)
            self.ids[i] = np.take_along_axis(all_ids, top, axis=1)
            self.scores[i] = np.take_along_axis(joined, top, axis=1)
        self.n += len(x)
        if self.n == self.targets[self.cursor]:
            self.cursor += 1

    def query(self, queries, den, fetch):
        if not self.cursor or self.n != self.targets[self.cursor - 1] or type(den) is not int or not 2 <= den <= 10**6:
            raise ValueError("unscheduled query or invalid budget")
        j = self.cursor - 1
        if queries.shape != self.directions[j].shape:
            raise ValueError("wrong head group")
        q = matrix(queries) / math.sqrt(128)
        result = []
        for h, u in enumerate(q):
            a = self.directions[j, h]
            t = max(0.0, (a @ u) / (a @ a)) if a @ a else 0.0
            r = radius((u - t * a)[None, :])
            hi = t * self.ceilings[j, h] + max(0.0, r - t * self.tilt) * self.cap
            ids = np.unique(
                np.concatenate((self.ids[j, h], np.arange(min(16, self.n)), np.arange(max(0, self.n - 32), self.n)))
            )
            k, v = fetch(h, ids)
            logits = (matrix(k) - self.center) @ u
            values = matrix(v)
            peak = logits.max()
            missing = self.n - len(ids)
            extra = 0.0
            if missing:
                # Guard the FP64 evaluation of the triangle bound. Refuse extreme projection coefficients.
                gap = peak - hi - 1e-5 * (1 + t)
                power = min(900, math.floor(gap / 0.694) - (missing - 1).bit_length())
                if t <= 1e4 and power >= (den - 1).bit_length():
                    extra = math.ldexp(1.0, -power)
                else:
                    rest = np.setdiff1d(np.arange(self.n), ids, assume_unique=True)
                    k, v = fetch(h, rest)
                    logits = np.concatenate((logits, (matrix(k) - self.center) @ u))
                    values = np.vstack((values, matrix(v)))
                    peak = logits.max()
                    missing = 0
            w = np.exp(logits - peak)
            z = w.sum() + extra
            result.append((w @ values / z, dict(rows=self.n - missing, extra=extra, bound=extra / z, peak=peak)))
        return result
