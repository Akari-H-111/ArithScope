"""Build compact per-group records before opening the edited branch."""

from pathlib import Path
import sys
from dataclasses import fields
import numpy as np
from experiments.shared_prefix import Moments


def freeze(source, out, n, rank):
    with np.load(source / f"{n}-anchor.npz") as data:
        a = data["q"]
    k, v = (np.load(source / (name + ".npy"), mmap_mode="r") for name in ("keys", "values"))
    records = []
    for i in range(28):
        for j in range(4):
            record = Moments.build(a[i, 7 * j : 7 * j + 7], k[i, j, :n], v[i, j, :n]).compress(rank)
            records.append(record)
    folder = out / f"{n}-{rank}"
    folder.mkdir(parents=True, exist_ok=True)
    packed = {f.name: np.stack([getattr(record, f.name) for record in records]) for f in fields(Moments)}
    if sum(a.nbytes for a in packed.values()) != sum(record.size for record in records):
        raise ArithmeticError("metadata mismatch")
    np.savez(folder / "summary.npz", **packed)
    with np.load(source / f"{n}-edit.npz") as data:
        np.savez(folder / "suffix.npz", **{name: data[name] for name in ("last", "k", "v")})
    print(n, rank, flush=True)


if __name__ == "__main__":
    for n in (1024, 4096, 8192, 16384):
        freeze(Path(sys.argv[1]), Path(sys.argv[2]), n, 8)
    freeze(Path(sys.argv[1]), Path(sys.argv[2]), 4096, 32)
