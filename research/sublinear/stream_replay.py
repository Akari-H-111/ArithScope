"""Post-hoc causal stress test at binary carries and just before them."""

import json
import numpy as np
from experiments.rank_attention import RankStream


def run():
    rng = np.random.default_rng(805)
    k = rng.integers(-10000, 10001, 16384)
    v = rng.uniform(-1, 1, (len(k), 4))
    v /= 2
    stream = RankStream()
    out = []
    for n, (key, value) in enumerate(zip(k, v, strict=True), 1):
        cost = stream.append([key], value)
        if n < 255 or (n & (n - 1) and n & (n + 1)):
            continue
        worst = 0.0
        for t in (0.0, 0.5, -0.5, 0.0001, -0.0001):
            y, info = stream.query([t])
            w = k[:n] * t
            w = np.exp(w - w.max())
            error = float(np.linalg.norm(y - w @ v[:n] / w.sum()))
            if not error <= info["radius"] + 1e-9:
                raise ArithmeticError("streaming certificate")
            worst = max(worst, error)
        out.append(
            dict(
                n=n,
                rebuilt_last=cost,
                rebuilt_total=stream.rebuilt,
                stored=sum(x.record_count for x in stream.runs.values()),
                records=info["records"],
                max_error=worst,
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=1))
