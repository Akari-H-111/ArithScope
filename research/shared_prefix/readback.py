"""Compare an isolated replay to the independently saved dense targets."""

import json
import sys
from pathlib import Path
import numpy as np


def probability(z):
    p = np.exp(z.astype(float) - z.max())
    return p / p.sum()


def readback(inputs, outputs, log):
    data = [json.loads(line) for line in Path(__file__).with_name("results.jsonl").read_text().splitlines()]
    proof = []
    for entry in log.read_text().splitlines():
        name, bounds = json.loads(entry)
        n, r = map(int, name.split("-"))
        den = 10 if r == 8 else 100
        (row,) = [x for x in data if (x["n"], x["rank"], x["branch"], x["den"]) == (n, r, "edit", den)]
        logits = np.load(outputs / (name + ".npy"))
        with np.load(inputs / f"{n}-edit.npz") as ref:
            target = ref["logits"]
        tv = float(0.5 * np.abs(probability(logits) - probability(target)).sum())
        if not (
            len(bounds) == 112
            and all(g[0] == 0 for g in row["groups"])
            and np.allclose(bounds, [g[1] for g in row["groups"]], rtol=0, atol=1e-11)
            and bool(logits.argmax() == target.argmax()) == row["top1"]
            and abs(tv - row["tv"]) < 1e-10
        ):
            raise ArithmeticError(name)
        proof.append(dict(name=name, groups=len(bounds), worst_bound=max(bounds), tv=tv))
    if {r["name"] for r in proof} != {"1024-8", "4096-8", "8192-8", "16384-8", "4096-32"} or len(proof) != 5:
        raise ArithmeticError("incomplete replay")
    return proof


if __name__ == "__main__":
    print(json.dumps(readback(*map(Path, sys.argv[1:])), allow_nan=False, indent=2))
