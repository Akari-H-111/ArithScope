"""Reusable softmax moments for a fixed visible prefix shared by all heads in one KV group."""

from dataclasses import dataclass
import math
import numpy as np


def rows(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all() or np.max(np.abs(a)) > 4096:
        raise ValueError("invalid vectors")
    return a


def weights(scores):
    m = scores.max(axis=-1)
    w = np.exp(scores - m[:, None])
    s = w.sum(axis=-1)
    return w / s[:, None], m + np.log(s)


def dense(q, k, v):
    q = rows(q)
    p, _ = weights(q @ rows(k).T / math.sqrt(q.shape[1]))
    return p @ rows(v)


@dataclass(frozen=True)
class Moments:
    n: int
    a: np.ndarray
    mean: np.ndarray
    value: np.ndarray
    log_z: np.ndarray
    radius: np.ndarray
    sigma: np.ndarray
    scale: float
    axes: np.ndarray
    eigen: np.ndarray
    response: np.ndarray
    tail: np.ndarray
    omitted: np.ndarray

    @classmethod
    def build(cls, anchor, k, v):
        k, v, anchor = map(rows, (k, v, anchor))
        n, d = k.shape
        if n != len(v) or anchor.shape[1] != d:
            raise ValueError("incompatible history")
        a = anchor / math.sqrt(d)
        p, log_z = weights(a @ k.T)
        mean = p @ k
        value = p @ v
        scale = float(np.linalg.norm(v, axis=1).max())
        radii = []
        sigma = []
        eigen = []
        axes = []
        response = []
        for w, c, u in zip(p, mean, value, strict=True):
            x = k - c
            y = v - u
            radii.append(float(np.linalg.norm(x, axis=1).max()))
            sigma.append(float(np.sqrt(w @ np.einsum("ij,ij->i", y, y))))
            wx = x.T * w
            eig, basis = np.linalg.eigh(wx @ x)
            basis = basis[:, ::-1].T
            axes.append(basis)
            eigen.append(np.maximum(0.0, eig[::-1]))
            response.append(basis @ (wx @ y))
        return cls(
            n,
            a,
            mean,
            value,
            log_z,
            np.array(radii),
            np.array(sigma),
            scale,
            np.array(axes),
            np.array(eigen),
            np.array(response),
            np.zeros(len(a)),
            np.zeros(len(a)),
        )

    def compress(self, r):
        if not 0 <= r <= self.axes.shape[1]:
            raise ValueError("rank unavailable")
        if r == self.axes.shape[1]:
            return self
        rem = self.response[:, r:]
        gram = rem @ rem.transpose(0, 2, 1)
        op = np.sqrt(np.abs(gram).sum(2).max(1))
        omitted = np.hypot(self.omitted, op)
        return Moments(
            self.n,
            self.a,
            self.mean,
            self.value,
            self.log_z,
            self.radius,
            self.sigma,
            self.scale,
            self.axes[:, :r].copy(),
            self.eigen[:, :r].copy(),
            self.response[:, :r].copy(),
            self.eigen[:, r].copy(),
            omitted,
        )

    @property
    def size(self):
        return 16 + sum(x.nbytes for x in vars(self).values() if isinstance(x, np.ndarray))

    def attempt(self, q, keys, values, eps):
        """The only K and V arguments are suffix rows. All heads must pass."""
        if not 0 < eps < 1:
            raise ValueError("invalid tolerance")
        q, k, v = map(rows, (q, keys, values))
        if q.shape != self.a.shape or k.shape[1] != q.shape[1] or len(v) != len(k) or v.shape[1] != self.value.shape[1]:
            raise ValueError("incompatible suffix")
        q = q / math.sqrt(q.shape[1])
        delta = q - self.a
        lengths = np.linalg.norm(delta, axis=1)
        b = self.radius * lengths
        if np.any(b > 80):
            return None
        coords = np.einsum("hrd,hd->hr", self.axes, delta)
        residual = delta - np.einsum("hr,hrd->hd", coords, self.axes)
        err = self.tail * np.einsum("hd,hd->h", residual, residual)
        second = (coords**2 * self.eigen).sum(1) + err
        # phi(b) = integral from 0 to 1 of (1-t) exp(tb) dt.
        phi = 0.5 * np.exp(b)
        use = b > 1.0e-4
        phi[use] = (np.expm1(b[use]) - b[use]) / b[use] ** 2
        ceiling = phi * (second + 1e-13 * lengths**2)
        scale = max(self.scale, float(np.linalg.norm(v, axis=1).max()))
        defect = np.minimum(np.sqrt(err) * self.sigma, np.linalg.norm(residual, axis=1) * self.omitted) / (scale or 1.0)
        prefix = self.log_z + np.einsum("hd,hd->h", delta, self.mean)
        p, logz = weights(q @ k.T)
        share = np.exp(-np.logaddexp(0.0, logz - prefix))
        divisor = 1 + share * ceiling
        bound = share * (ceiling + defect) / divisor
        if not np.all(bound <= eps):
            return None
        summary = self.value + np.einsum("hr,hrd->hd", coords, self.response)
        approx = (share[:, None] * summary + (1 - share)[:, None] * (p @ v)) / divisor[:, None]
        return approx, bound


def group(index, q, k, v, eps, fetch):
    """Read the shared prefix once, only if the joint test fails."""
    answer = index.attempt(q, k, v, eps)
    if answer is not None:
        return answer[0], answer[1], 0
    keys, values = fetch()
    if len(keys) != index.n or len(values) != index.n:
        raise ValueError("prefix length changed")
    exact = dense(q, np.concatenate((keys, k)), np.concatenate((values, v)))
    return exact, np.zeros(len(q)), index.n
