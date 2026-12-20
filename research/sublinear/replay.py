import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.box_attention import BoxIndex
from research.crt_content.replay import PIN

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text())


def measure(k, v, q, layout, den, kind):
    index = BoxIndex(k, v, CFG["page"], layout)
    result, stats = index.query(q, den)
    a = np.einsum("ij,kj->ik", q, k, dtype=np.float64) / np.sqrt(128)
    p = np.exp(a - a.max(axis=1, keepdims=True))
    exact = (p / p.sum(axis=1, keepdims=True)) @ v.astype(float)
    scale = np.linalg.norm(v.astype(float), axis=1).max()
    errors = np.linalg.norm(result - exact, axis=1) / (scale or 1)
    if not np.all(errors <= 1 / den + 1e-9):
        raise ArithmeticError("error gate")
    return dict(
        kind=kind, n=len(k), layout=layout, den=den, metadata=index.index_bytes, max_error=float(errors.max()), **stats
    )


def replay(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PIN:
            raise ValueError("capture mismatch")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            query, key, value = (z[a] for a in ("q", "k", "v"))
            if list(z["layers"]) != CFG["layers"] or list(z["probes"]) != list(range(1023, 16384, 1024)):
                raise ValueError("metadata")
    data = []
    for li, layer in enumerate(CFG["layers"]):
        for n in CFG["lengths"]:
            for j in range(4):
                q = query[li, n // 1024 - 1, 7 * j : 7 * j + 7]
                for layout in CFG["layouts"]:
                    for den in CFG["denominators"]:
                        row = measure(key[li, j, :n], value[li, j, :n], q, layout, den, "capture")
                        data.append(dict(layer=layer, group=j, **row))
        print(layer, file=sys.stderr, flush=True)
    return data


def synthetic():
    out = []
    q = np.zeros((7, 128), np.float16)
    q[:, 0] = np.arange(4, 11)
    for n in (256, 1024, 4096, 16384, 65536):
        k = np.zeros((n, 128), np.float16)
        v = np.random.default_rng(300 + n).uniform(-1, 1, (n, 128)).astype(np.float16)
        for kind in ("smooth", "spike", "alternating"):
            if kind == "smooth":
                k[:, 0] = np.linspace(-1, 1, n)
            elif kind == "spike":
                k[:, 0] = 0
                k[n // 3, 0] = 128
            else:
                k[:, 0] = np.where(np.arange(n) % 2, 1, -1)
            out.append(measure(k, v, q, "input", 10, kind))
    return out


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1]) if len(sys.argv) > 1 else synthetic(), indent=1, allow_nan=False))
