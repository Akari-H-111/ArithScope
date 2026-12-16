"""Local replay. The private source is supplied as a command-line path."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())
PIN = "2559ab602feba72423a3bd9702136a111a4892fbd60a45c3c1a881f8f6b2bbcb"


def coarse(q, bits):
    m, e = np.frexp(q)
    return np.ldexp(np.rint(m * (2 ** (bits + 1))), e - bits - 1)


def softmax(x):
    y = np.exp(x - x.max(axis=1, keepdims=True))
    return y / y.sum(axis=1, keepdims=True)


def compare(q, k, v, bits, refine=False):
    width = math.sqrt(k.shape[1])
    centered = k - k.mean(axis=0)
    def norm(x):
        return np.linalg.norm(x, axis=1)
    old = 2 * norm(k).max()
    upper = min(old, 2 * norm(centered).max())
    diameter = upper
    if len(k) <= 1024:
        sq = norm(centered)**2
        diameter = np.sqrt((sq[:, None] + sq[None, :] - 2 * (centered @ centered.T)).max())
    v = v / norm(v).max()
    base = coarse(q, bits)
    r = q - base
    a, b = q @ k.T / width, base @ k.T / width
    gap = np.ptp(a - b, axis=1)
    budget = norm(r) / width
    if (gap > budget * diameter + 1e-10).any() or diameter > upper + 1e-10:
        raise ArithmeticError("diameter")
    exact, plug = softmax(a) @ v, softmax(b) @ v
    rows = {"unscaled": norm(plug - exact)}
    for name, spread in (("origin", budget * old), ("center", budget * upper),
                         ("projected", gap), ("diameter", budget * diameter)):
        limit = np.tanh(spread / 2)
        err = norm((1 - limit**2)[:, None] * plug - exact)
        if (err > limit + 1e-10).any() or (rows["unscaled"] > 2*np.tanh(spread/4) + 1e-10).any():
            raise ArithmeticError(name)
        if name != "diameter" or len(k) <= 1024:
            rows[name] = limit
            rows[name + "_error"] = err
    if refine:
        variance = softmax(b) @ (v*v).sum(axis=1) - (plug*plug).sum(axis=1)
        if (variance < -1e-12).any():
            raise ArithmeticError("negative variance")
        gate = np.sqrt(np.maximum(variance, 0)) * np.sinh(budget * upper / 2)
        use = gate <= rows["center"]
        rows["chosen"] = np.minimum(rows["center"], gate)
        rows["chosen_error"] = np.where(use, rows["unscaled"], rows["center_error"])
        if (rows["chosen_error"] > rows["chosen"] + 1e-10).any():
            raise ArithmeticError("variance bound")
    if not all(np.isfinite(x).all() for x in rows.values()):
        raise ArithmeticError("nonfinite")
    return rows


def replay(path, refine=False):
    with open(path, "rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != PIN:
            raise ValueError("wrong capture")
        fp.seek(0)
        with np.load(fp, allow_pickle=False) as data:
            q, k, v = (data[key] for key in ("q","k","v"))
            if list(data["layers"]) != CONFIG["layers"] or list(data["probes"]) != list(range(1023,16384,1024)):
                raise ValueError("metadata")
    if q.shape != (5,16,28,128) or k.shape != v.shape or k.shape != (5,4,16384,128):
        raise ValueError("shape")
    results = []
    for n in CONFIG["lengths"]:
        for bits in CONFIG["retained_fraction_bits"]:
            blocks = []
            for i in range(5):
                for j in range(4):
                    x = q[i, n//1024-1, 7*j:7*j+7].astype(float)
                    blocks.append(compare(x, k[i,j,:n].astype(float), v[i,j,:n].astype(float), bits, refine))
            rows = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
            metrics = {key: dict(median=float(np.median(x)), maximum=float(x.max()),
                                  within_01=int((x <= .1).sum())) for key,x in rows.items()}
            results.append(dict(length=n, bits=bits, heads=len(rows["center"]), metrics=metrics,
                                center_shrink_worse=int((rows["center_error"] > rows["unscaled"]).sum())))
            if refine:
                results[-1].update(unscaled_chosen=int((rows["chosen"] < rows["center"]).sum()),
                                   worse_than_unscaled=int((rows["chosen_error"] > rows["unscaled"]).sum()),
                                   worse_than_scaled=int((rows["chosen_error"] > rows["center_error"]).sum()))
    return results


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1], "--refine" in sys.argv[2:]), indent=2, allow_nan=False))
