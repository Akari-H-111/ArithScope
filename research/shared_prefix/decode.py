"""Run complete last-token decodes on immutable branch histories, one layer at a time."""

import json
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx

from experiments.shared_prefix import Moments, dense, group
from research.shared_prefix.capture import checked

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text())


def projections(layer, x, pos):
    attn = layer.self_attn
    norm = layer.input_layernorm(x)
    q = attn.rope(attn.q_proj(norm).reshape(1, 28, 1, 128), offset=pos)
    k = attn.rope(attn.k_proj(norm).reshape(1, 4, 1, 128), offset=pos)
    v = attn.v_proj(norm).reshape(1, 4, 1, 128)
    mx.eval(q, k, v)
    return tuple(np.array(z[0, :, 0, :]) for z in (q, k, v))


def finish(layer, x, y):
    merged = mx.array(np.vstack(y).reshape(1, 1, 3584), dtype=x.dtype)
    r = x + layer.self_attn.o_proj(merged)
    result = r + layer.mlp(layer.post_attention_layernorm(r))
    mx.eval(result)
    return result


def probability(z):
    p = np.exp(z.astype(float) - z.max())
    return p / p.sum()


def decode_one(index, q, k, v, eps, prefix):
    reads = []

    def fetch():
        reads.append(index.n)
        return prefix

    y, b, count = group(index, q, k, v, eps, fetch)
    if reads != ([index.n] if count else []):
        raise ArithmeticError("incorrect prefix access")
    # Audit only after the decision. No reference data enters the decoder.
    K, V = prefix
    target = dense(q, np.vstack((K, k)), np.vstack((V, v)))
    scale = max(index.scale, np.linalg.norm(v.astype(float), axis=1).max())
    errors = np.linalg.norm(target - y, axis=1) / (scale or 1.0)
    if not (np.all(errors <= b + 1e-9) and np.all(b <= eps)):
        raise ArithmeticError("invalid certificate")
    return y, [
        int(count),
        float(b.max()),
        float(errors.max()),
        float(np.linalg.norm(q.astype(float) / np.sqrt(128) - index.a, axis=1).max()),
    ]


def run(model, source, n):
    keys, values = (np.load(source / (a + ".npy"), mmap_mode="r") for a in ("keys", "values"))
    with np.load(source / f"{n}-anchor.npz") as data:
        anchor = data["q"]
    branches = {}
    for tag in ("edit", "change"):
        with np.load(source / f"{n}-{tag}.npz") as z:
            branches[tag] = {a: z[a] for a in ("last", "k", "v", "logits")}
    arms = [tuple(arm) for arm in CFG["arms"]]
    controls = [(tag, -1, 0) for tag in branches]
    paths = arms + controls
    states = {arm: model.model.embed_tokens(mx.array([[int(branches[arm[0]]["last"])]])) for arm in paths}
    history = {arm: [] for arm in arms}
    sizes = {}
    for i, layer in enumerate(model.layers):
        params = {a: projections(layer, x, n + 27) for a, x in states.items()}
        results = {a: [] for a in paths}
        for j in range(4):
            heads = slice(7 * j, 7 * j + 7)
            prefix = keys[i, j, :n], values[i, j, :n]
            base = Moments.build(anchor[i, heads], *prefix)
            modes = {r: base.compress(r) for r in {a[1] for a in arms}}
            for arm in paths:
                tag, r, den = arm
                q, k, v = params[arm]
                sk = np.vstack((branches[tag]["k"][i, j], k[j]))
                sv = np.vstack((branches[tag]["v"][i, j], v[j]))
                if r == -1:
                    results[arm].append(dense(q[heads], np.vstack((prefix[0], sk)), np.vstack((prefix[1], sv))))
                    continue
                out, row = decode_one(modes[r], q[heads], sk, sv, 1 / den, prefix)
                sizes[arm] = modes[r].size
                history[arm].append(row)
                results[arm].append(out)
        states = {a: finish(layer, x, results[a]) for a, x in states.items()}
        if i % 7 == 6:
            print(n, i, [sum(r[0] == 0 for r in history[a]) for a in arms], file=sys.stderr, flush=True)
            mx.clear_cache()
    baseline = {arm[0]: np.array(model.lm_head(model.model.norm(states[arm]))[0, 0]) for arm in controls}
    for arm in arms:
        tag, r, den = arm
        logits = np.array(model.lm_head(model.model.norm(states[arm]))[0, 0])
        ref = branches[tag]["logits"]
        tv = float(np.abs(probability(logits) - probability(ref)).sum() * 0.5)
        if not 0 <= tv <= 1:
            raise ArithmeticError("invalid probabilities")
        yield dict(
            n=n,
            branch=tag,
            rank=r,
            den=den,
            summary_bytes=sizes[arm],
            groups=history[arm],
            tv=tv,
            matched_tv=float(np.abs(probability(logits) - probability(baseline[tag])).sum() * 0.5),
            matched_top1=bool(logits.argmax() == baseline[tag].argmax()),
            numeric_tv=float(np.abs(probability(ref) - probability(baseline[tag])).sum() * 0.5),
            top1=bool(logits.argmax() == ref.argmax()),
        )


if __name__ == "__main__":
    model, _ = checked(Path(sys.argv[1]))
    for n in CFG["lengths"]:
        for row in run(model, Path(sys.argv[2]), n):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
