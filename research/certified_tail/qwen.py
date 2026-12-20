"""Post-hoc comparison on a private, hash-checked capture."""

import hashlib
import json
import sys
import numpy as np
from experiments.phase_candidates import Schedule
from research.crt_content.replay import PIN


def audit(bank, queries, k, v, den):
    n = len(k)
    reads = [[] for _ in range(7)]

    def fetch(h, ids):
        reads[h].append(ids)
        return k[ids], v[ids]

    out = bank.query(queries, den, fetch)
    logits = queries.astype(float) @ k.astype(float).T / np.sqrt(128)
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    ref = (w / w.sum(axis=1, keepdims=True)) @ v.astype(float)
    scale = np.linalg.norm(v.astype(float), axis=1).max()
    stats = []
    for h, (y, meta) in enumerate(out):
        ids = np.concatenate(reads[h])
        if len(ids) != len(np.unique(ids)) or len(ids) != meta["rows"] or not 0 <= ids.min() <= ids.max() < n:
            raise ArithmeticError("invalid access trace")
        err = float(np.linalg.norm(y - ref[h]) / (scale or 1))
        if not err <= meta["bound"] + 1e-9 or not meta["bound"] <= 1 / den:
            raise ArithmeticError("invalid error certificate")
        if len(ids) < n:
            omitted = np.setdiff1d(np.arange(n), ids)
            shift = meta["peak"] + bank.center @ queries[h].astype(float) / np.sqrt(128)
            tail = logits[h, omitted]
            high = tail.max()
            if not high + np.log(np.exp(tail - high).sum()) <= shift + np.log(meta["extra"]) + 1e-9:
                raise ArithmeticError("omitted mass")
        stats.append([len(ids), float(meta["bound"]), err])
    union = len(np.unique(np.concatenate([a for s in reads for a in s])))
    return dict(den=den, union=union, heads=stats)


def run(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PIN:
            raise ValueError("wrong capture")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            qs, ks, vs = (z[a] for a in ("q", "k", "v"))
            if z["layers"].tolist() != [0, 7, 14, 21, 27] or z["probes"].tolist() != list(range(1023, 16384, 1024)):
                raise ArithmeticError("metadata")
    result = []
    for i, layer in enumerate([0, 7, 14, 21, 27]):
        for j in range(4):
            k, v = ks[i, j], vs[i, j]
            q = qs[i, :, 7 * j : 7 * j + 7]
            targets = list(range(2048, 16385, 1024))
            for rotated in (True, False):
                bank = Schedule(k[:1024], q[0], targets, 512, rotated=rotated)
                for p, n in enumerate(targets, 1):
                    bank.append(k[n - 1024 : n])
                    for den in (10, 100):
                        r = audit(bank, q[p], k[:n], v[:n], den)
                        result.append(
                            dict(
                                layer=layer,
                                group=j,
                                rotated=rotated,
                                n=n,
                                stored=bank.nbytes,
                                metadata=bank.read_bytes,
                                products=bank.products,
                                **r,
                            )
                        )
        print(layer, sum(sum(h[0] < r["n"] for h in r["heads"]) for r in result), file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False, separators=(",", ":")))
