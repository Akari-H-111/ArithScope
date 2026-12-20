"""Decode without a raw-prefix argument or any reference queries or logits."""

import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from experiments.shared_prefix import Moments
from research.shared_prefix.capture import checked
from research.shared_prefix.decode import projections, finish


def run(model, folder, den):
    with np.load(folder / "summary.npz", allow_pickle=False) as data:
        fields = dict(data)
    with np.load(folder / "suffix.npz", allow_pickle=False) as data:
        if (
            set(data.files) != {"k", "v", "last"}
            or data["k"].shape != (28, 4, 27, 128)
            or data["v"].shape != (28, 4, 27, 128)
        ):
            raise ValueError("wrong suffix")
        k, v = data["k"], data["v"]
        x = model.model.embed_tokens(mx.array([[int(data["last"])]]))
    n = int(fields["n"][0])
    bound = []
    for i, layer in enumerate(model.layers):
        q, key, value = projections(layer, x, n + 27)
        out = []
        for h in range(4):
            moment = Moments(**{name: a[4 * i + h] for name, a in fields.items()})
            result = moment.attempt(
                q[h * 7 : h * 7 + 7], np.vstack((k[i, h], key[h])), np.vstack((v[i, h], value[h])), 1 / den
            )
            if result is None:
                raise ArithmeticError((i, h, "raw prefix needed"))
            y, b = result
            bound.append(float(b.max()))
            out.append(y)
        x = finish(layer, x, out)
    logits = np.array(model.lm_head(model.model.norm(x))[0, 0])
    return logits, bound


if __name__ == "__main__":
    model, _ = checked(Path(sys.argv[1]), check_text=False)
    base = Path(sys.argv[2])
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True, parents=True)
    for name in ["1024-8", "4096-8", "8192-8", "16384-8", "4096-32"]:
        logits, bounds = run(model, base / name, 100 if name.endswith("-32") else 10)
        np.save(out / (name + ".npy"), logits)
        print(json.dumps([name, bounds]), flush=True)
