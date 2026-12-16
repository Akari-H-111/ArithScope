import hashlib
import json
import math
import sys

import numpy as np

from experiments.rank_attention import RankIndex
from research.crt_content.replay import PIN


def dense(z, v):
    w = np.exp(z - z.max())
    return (w / w.sum()) @ v


def rays(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PIN:
            raise ValueError("wrong capture")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            qs, ks, vs = (z[a] for a in ("q", "k", "v"))
            if z["layers"].tolist() != [0, 7, 14, 21, 27] or z["probes"].tolist() != list(range(1023, 16384, 1024)):
                raise ArithmeticError("metadata")
    out = []
    for n in (4096, 8192, 16384):
        for i in range(5):
            for j in range(4):
                k = ks[i, j, :n].astype(float)
                v = vs[i, j, :n].astype(float)
                v = v / np.linalg.norm(v, axis=1).max()
                rho = np.linalg.norm(k - k.mean(axis=0), axis=1).max()
                for h in range(7 * j, 7 * j + 7):
                    a = qs[i, n // 1024 - 2, h].astype(float) / np.sqrt(128)
                    scores = k @ a
                    # The build has no access to the later query.
                    indices = [RankIndex(scores[:, None], v, den) for den in (10, 100)]
                    q = qs[i, n // 1024 - 1, h].astype(float) / np.sqrt(128)
                    t = (q @ a) / (a @ a) if a @ a else 0.0
                    target = dense(k @ q, v)
                    projected = dense(t * scores, v)
                    correction = 2 * math.tanh(rho * np.linalg.norm(q - t * a) / 2)
                    for tree in indices:
                        approx, info = tree.query([t])
                        diff = np.linalg.norm(projected - approx)
                        total = np.linalg.norm(target - approx)
                        gate = info["radius"] + correction
                        if not (diff <= info["radius"] + 1e-9 and total <= gate + 1e-9):
                            raise ArithmeticError("invalid bounds")
                        out.append(
                            dict(
                                n=n,
                                layer=i,
                                head=h,
                                den=tree.denominator,
                                records=info["records"],
                                stored=tree.record_count,
                                estimated=info["radius"],
                                projected_error=float(diff),
                                original_error=float(total),
                                bound=gate,
                                accept=bool(gate <= 1 / tree.denominator),
                            )
                        )
            print("completed", n, i, file=sys.stderr, flush=True)
    return out


def synthetic():
    rng = np.random.default_rng(147)
    out = []
    for d, n in ((1, 65536), (2, 64), (3, 7)):
        k = rng.integers(-200, 201, (n, d))
        v = rng.uniform(-1, 1, (n, 4))
        v /= np.linalg.norm(v, axis=1).max()
        idx = RankIndex(k, v, 10)
        queries = [np.zeros(d)] + list(rng.normal(size=(64, d)) / 200)
        if d == 2:
            queries.extend([[a[1] - b[1], b[0] - a[0]] for a, b in zip(k, k[1:])])
        errors = []
        for q in queries:
            y, info = idx.query(q)
            e = np.linalg.norm(y - dense(k @ q, v))
            if not e <= info["radius"] + 1e-9:
                raise ArithmeticError("counterexample")
            errors.append([info["cuts"], info["records"], info["radius"], e])
        out.append(
            dict(
                d=d,
                n=n,
                cells=len(idx.cells),
                stored=idx.record_count,
                planes=idx.locator.planes,
                queries=len(queries),
                maxima=np.max(errors, axis=0).tolist(),
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(rays(sys.argv[1]) if len(sys.argv) > 1 else synthetic(), allow_nan=False, indent=1))
