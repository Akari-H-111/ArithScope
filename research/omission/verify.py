"""Audit the fetch log against a dense calculation. The checker never supplies scores to the planner."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.omit_kv import attend, norm_codes, pack
from research.crt_content.replay import PIN

HERE = Path(__file__).parent


def require(cond):
    if not cond:
        raise ArithmeticError("invalid omission certificate")


def verify(path):
    with open(path, "rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == PIN)
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            queries, keys, values = (z[a] for a in ("q", "k", "v"))
            layers = z["layers"].tolist()
    checks = 0
    for name in ("pilot", "refined"):
        records = json.loads((HERE / (name + ".json")).read_text())
        for row in records:
            n, b, d, j, i = row["n"], row["bits"], row["denominator"], row["group"], layers.index(row["layer"])
            q = queries[i, n // 1024 - 1, 7 * j : 7 * j + 7]
            k, v = keys[i, j, :n], values[i, j, :n]
            codes = None if name == "pilot" else norm_codes(v)[0]
            high, low = pack(k, b)
            accessed = {}

            def read(field, array, ids, accessed=accessed):
                require(field not in accessed)
                accessed[field] = ids.copy()
                return array[ids]

            decision = attend(
                q,
                high,
                lambda ids, low=low, read=read: read("low", low, ids),
                lambda ids, v=v, read=read: read("v", v, ids),
                d,
                codes,
            )
            ki = accessed.get("low", np.arange(n))
            vi = accessed["v"]
            require(len(ki) == row["refined"] and len(vi) == row["values"])
            digest = hashlib.sha256()
            for ids in (ki, vi):
                digest.update(len(ids).to_bytes(4, "little"))
                digest.update(ids.astype("<i4").tobytes())
            require(digest.hexdigest() == row["ids_sha256"])
            kept, fetched = np.zeros(n, bool), np.zeros(n, bool)
            kept[ki], fetched[vi] = True, True
            require(np.all(kept | ~fetched))
            missing = kept & ~fetched
            z = np.einsum("hd,nd->hn", q, k, dtype=np.float64) / np.sqrt(128)
            w = np.exp(z - z.max(axis=1, keepdims=True))
            norms = np.linalg.norm(v.astype(float), axis=1)
            scale = norms.max()
            if codes is not None:
                require(np.all(norms / scale <= codes.astype(float) / 255 + 1e-14))
            exact = w @ v.astype(float) / w.sum(axis=1, keepdims=True)
            refined = w[:, kept].sum(axis=1)
            known = (w[:, missing] * (norms[missing] / scale)).sum(axis=1)
            tail = w[:, ~kept].sum(axis=1)
            ratio = (decision.upper + decision.dropped) / (decision.upper + decision.refined)
            require(np.all((known + tail) / (refined + tail) <= ratio + 1e-10))
            require(np.all(ratio <= 1 / d))
            errors = np.linalg.norm(decision.output - exact, axis=1) / scale
            require(np.all(errors <= ratio + 1e-10))
            require(abs(errors.max() - row["max_error"]) <= 1e-10)
            require(abs(ratio.max() - row["max_bound"]) <= 1e-14)
            checks += len(q)
    return checks


if __name__ == "__main__":
    print(verify(sys.argv[1]))
