"""Certified pruning and aggregation for static causal attention snapshots."""

from dataclasses import dataclass

import numpy as np

from experiments.omit_kv import GRID, scores


@dataclass(frozen=True)
class Level:
    low: np.ndarray
    high: np.ndarray
    total: np.ndarray


class BoxIndex:
    def __init__(self, k, v, page=16, layout="input"):
        if (
            k.ndim != 2
            or k.shape != v.shape
            or k.shape[1] != 128
            or not 0 < len(k) <= 2**20
            or k.dtype != np.float16
            or v.dtype != np.float16
        ):
            raise ValueError("expected matching nonempty FP16 snapshots")
        if type(page) is not int or not 1 <= page <= len(k) or layout not in ("input", "norm"):
            raise ValueError("invalid page or layout")
        if not (np.max(np.abs(k)) <= 512 and np.max(np.abs(v)) <= 128):
            raise ValueError("snapshot outside supported range")
        if layout == "norm":
            order = np.argsort(-np.linalg.norm(k.astype(float), axis=1), kind="stable")
            k, v = k[order], v[order]
        self.keys, self.values = k.copy(), v.copy()
        self.n, self.page = len(k), page
        cuts = np.arange(0, len(k), page)
        a, b = np.minimum.reduceat(k, cuts, axis=0), np.maximum.reduceat(k, cuts, axis=0)
        total = np.add.reduceat(v, cuts, axis=0, dtype=np.float64)
        self.levels = [Level(a, b, total)]
        while len(a) > 1:
            cuts = np.arange(0, len(a), 2)
            a, b = np.minimum.reduceat(a, cuts, axis=0), np.maximum.reduceat(b, cuts, axis=0)
            total = np.add.reduceat(total, cuts, axis=0)
            self.levels.append(Level(a, b, total))

    @property
    def index_bytes(self):
        return sum(a.nbytes for lv in self.levels for a in (lv.low, lv.high, lv.total))

    def query(self, q, denominator=10):
        if (
            denominator not in (10, 100)
            or q.ndim != 2
            or not len(q)
            or q.shape[1] != 128
            or q.dtype != np.float16
            or not np.max(np.abs(q)) <= 128
        ):
            raise ValueError("unsupported query")
        n, h = self.n, len(q)
        # floor(log2 count)*0.693 is a lower bound on log count.
        gap = ((4 * n * denominator - 1).bit_length() * 694 * GRID + 999) // 1000
        budget = GRID // (4 * denominator)
        witness = np.full(h, -(2**60), dtype=np.int64)
        idx = np.array([0])
        live = np.ones((h, 1), dtype=bool)
        state = dict(boxes=0, sums=0, keys=0, values=0)
        per_head = np.zeros(h, dtype=np.int64)
        dropped = np.zeros(h, dtype=np.int64)
        merged = np.zeros(h, dtype=np.int64)
        pieces = []
        for k in reversed(range(len(self.levels))):
            lv = self.levels[k]
            width = self.page << k
            size = np.minimum(width, n - idx * width)
            state["boxes"] += len(idx)
            lo, hi = scores(q, lv.low[idx], lv.high[idx])
            bonus = np.fromiter(((int(c).bit_length() - 1) * 693 * GRID // 1000 for c in size), dtype=np.int64)
            witness = np.maximum(witness, (lo + bonus).max(axis=1))
            skip = live & (hi <= witness[:, None] - gap)
            dropped += skip @ size
            accept = live & ~skip & (hi - lo <= budget)
            merged += accept @ size
            used = accept.any(axis=0)
            if used.any():
                state["sums"] += int(used.sum())
                pieces.append((lo[:, used] / GRID, accept[:, used], size[used], lv.total[idx[used]]))
            todo = live & ~(accept | skip)
            active = todo.any(axis=0)
            if not active.any():
                break
            if k:
                children = (idx[active, None] * 2 + np.arange(2)).ravel()
                valid = children < len(self.levels[k - 1].low)
                idx = children[valid]
                live = todo[:, active].repeat(2, axis=1)[:, valid]
            else:
                ids = (idx[active, None] * width + np.arange(width)).ravel()
                ids = ids[ids < n]
                live = todo[:, active].repeat(width, axis=1)[:, : len(ids)]
                keys = self.keys[ids]
                state["keys"] = len(ids)
                per_head = live.sum(axis=1)
                low, high = scores(q, keys, keys)
                witness = np.maximum(witness, low.max(axis=1))
                omit = live & (high <= witness[:, None] - gap)
                dropped += omit.sum(axis=1)
                live &= ~omit
                selected = live.any(axis=0)
                state["values"] = int(selected.sum())
                if selected.any():
                    logits = q.astype(float) @ keys[selected].astype(float).T / np.sqrt(128)
                    pieces.append(
                        (logits, live[:, selected], np.ones(selected.sum()), self.values[ids[selected]].astype(float))
                    )
        if not pieces:
            raise ArithmeticError("no retained mass")
        peak = np.maximum.reduce([np.where(mask, z, -np.inf).max(1) for z, mask, _, _ in pieces])
        denom = np.zeros(h)
        num = np.zeros((h, 128))
        covered = dropped.copy()
        for logits, mask, sizes, values in pieces:
            w = np.exp(np.where(mask, logits - peak[:, None], -np.inf))
            denom += w @ sizes
            num += w @ values
            covered += mask @ sizes.astype(np.int64)
        if not np.all(covered == n) or not np.all(denom > 0):
            raise ArithmeticError("broken partition")
        state.update(
            payload=512 * state["boxes"] + 1024 * state["sums"] + 256 * (state["keys"] + state["values"]),
            head_keys=per_head.tolist(),
            dropped=dropped.tolist(),
            merged=merged.tolist(),
        )
        return num / denom[:, None], state
