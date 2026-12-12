import math
from collections.abc import Iterable
from typing import NamedTuple


def _logsumexp(values: Iterable[float]) -> float:
    terms = tuple(values)
    peak = max(terms)
    if peak == -math.inf:
        return peak
    return peak + math.log(math.fsum(math.exp(x - peak) for x in terms))


class _Counts(NamedTuple):
    block: int
    token: int
    votes: tuple[int, ...]


class CopyCounter:
    """E10 with leaders at visits v % copies == origin, shared across residues.

    The prior is uniform over origins unless fixed. Origin 0 recovers E10.
    """

    def __init__(
        self, period: int, copies: int, vocab_size: int = 16, noise: float = 0.5, *, origin: int | None = None
    ):
        if any(type(n) is not int or n < 1 for n in (period, copies, vocab_size)):
            raise ValueError("period, copies and vocab_size must be positive integers")
        if origin is not None and (type(origin) is not int or not 0 <= origin < copies):
            raise ValueError("origin must be in range(copies)")
        if not 0 <= noise <= 1:
            raise ValueError("noise must be in [0, 1]")
        self._period = period
        self._copies = copies
        self._symbols = range(vocab_size)
        self._log_miss = math.log(noise) - math.log(vocab_size) if noise else -math.inf
        self._log_signal = math.log1p(-noise) if noise < 1 else -math.inf
        self._log_ratio = _logsumexp((self._log_miss, self._log_signal)) - self._log_miss
        self._empty = (0,) * vocab_size
        self._counts: dict[tuple[int, int], _Counts] = {}
        self._time = 0
        self.log_evidence = 0.0
        self.origin_log_probs = tuple(
            -math.log(copies) if origin is None else (0.0 if s == origin else -math.inf) for s in range(copies)
        )

    def _posterior(self, votes: tuple[int, ...]) -> tuple[float, ...]:
        peak = max(votes)
        logits = tuple(0.0 if c == peak else (c - peak) * self._log_ratio for c in votes)
        z = _logsumexp(logits)
        return tuple(x - z for x in logits)

    def update(self, token: int | None) -> tuple[float, ...]:
        """Return log P(motif[t % period] | prefix through t). None hides a token and advances time."""
        if token is not None and (type(token) is not int or token not in self._symbols):
            raise ValueError("token must be a vocabulary index or None")
        visit, r = divmod(self._time, self._period)
        weights = list(self.origin_log_probs)
        pending = {}
        components = []
        for s, weight in enumerate(weights):
            if weight == -math.inf:
                continue
            block = (visit - s) // self._copies
            last = self._counts.get((s, r))
            votes = last.votes if last else self._empty
            posterior = self._posterior(votes)
            if token is not None:
                if last and last.block == block:
                    if last.token != token:
                        weights[s] = -math.inf
                        continue
                else:
                    # The first visible member of a block costs one predictive likelihood.
                    weights[s] += _logsumexp((self._log_miss, self._log_signal + posterior[token]))
                    votes = tuple(c + (a == token) for a, c in enumerate(votes))
                    pending[s, r] = _Counts(block, token, votes)
                    posterior = self._posterior(votes)
            components.append((s, posterior))

        z = _logsumexp(weights)
        if z == -math.inf:
            raise ValueError("impossible prefix under the copy law")
        self._counts.update(pending)
        self.origin_log_probs = tuple(w - z for w in weights)
        self.log_evidence += z
        self._time += 1
        return tuple(_logsumexp(self.origin_log_probs[s] + p[a] for s, p in components) for a in self._symbols)
