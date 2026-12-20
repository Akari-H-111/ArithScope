"""Post-hoc edits. Reuse one frozen index without refitting any branch."""

import json
from pathlib import Path
import sys
import mlx.core as mx
from mlx_lm.models.cache import KVCache
import numpy as np
from experiments.shared_prefix import Moments
from research.shared_prefix.capture import TEXT, checked, evaluate
from research.shared_prefix.decode import projections, finish, decode_one, probability

EDITS = [
    ("7", "9"),
    ("mathematical", "scientific"),
    ("result", "claim"),
    ("one", "two"),
    ("why", "that"),
    ("Answer", "Summary"),
    ("mathematical result", "open question"),
]


def run(model, tok, root):
    n = 16384
    with np.load(root / "isolated/16384-8/summary.npz") as data:
        fields = dict(data)
    summaries = [Moments(**{name: x[i] for name, x in fields.items()}) for i in range(112)]
    keys, values = [np.load(root / (name + ".npy"), mmap_mode="r") for name in ("keys", "values")]
    prefix = [(mx.array(k[None]), mx.array(v[None]), n) for k, v in zip(keys, values, strict=True)]
    mx.eval(*[a for pair in prefix for a in pair[:2]])
    for old, new in EDITS:
        text = TEXT.format("7", ":")
        assert old in text
        ids = tok.encode(text.replace(old, new), add_special_tokens=False).ids
        if len(ids) != 28:
            raise ValueError("branch length")
        cache = [KVCache() for _ in prefix]
        for h, c in zip(prefix, cache, strict=True):
            c.state = h
        evaluate(model, ids[:-1], cache)
        token = mx.array([[ids[-1]]])
        ref = np.array(model(token, cache=cache)[0, 0])
        x = model.model.embed_tokens(token)
        stats = []
        for i, layer in enumerate(model.layers):
            q, k, v = projections(layer, x, n + 27)
            out = []
            for h in range(4):
                sk = np.vstack((np.array(cache[i].keys[0, h, n : n + 27]), k[h]))
                sv = np.vstack((np.array(cache[i].values[0, h, n : n + 27]), v[h]))
                y, row = decode_one(summaries[4 * i + h], q[7 * h : 7 * h + 7], sk, sv, 0.1, (keys[i, h], values[i, h]))
                out.append(y)
                stats.append(row)
            x = finish(layer, x, out)
        logits = np.array(model.lm_head(model.model.norm(x))[0, 0])
        tv = float(np.abs(probability(logits) - probability(ref)).sum() * 0.5)
        yield dict(old=old, new=new, groups=stats, top1=bool(logits.argmax() == ref.argmax()), tv=tv)
        del cache
        mx.clear_cache()


if __name__ == "__main__":
    model, tok = checked(Path(sys.argv[1]))
    for row in run(model, tok, Path(sys.argv[2])):
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
