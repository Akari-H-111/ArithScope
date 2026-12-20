"""Free generation, separately with a bounded KV sketch and with full draft verification."""

import json
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
from experiments.online_decode import Rolling, accept
from research.free_decode.qwen import LIMIT, STOP, CASES, project, prefix, verify
from research.shared_prefix.capture import checked


def propose(model, bank, last, budget):
    ids = []
    tail = np.empty((28, 4, 2, budget, 128), np.float16)
    for t in range(budget):
        x = model.model.embed_tokens(mx.array([[last]]))
        for i, layer in enumerate(model.layers):
            q, k, v = project(layer, x, bank.n + t)
            tail[i, :, 0, t] = k[:, 0]
            tail[i, :, 1, t] = v[:, 0]
            y = bank.read(i, q, tail[i, :, :, : t + 1])
            r = x + layer.self_attn.o_proj(mx.array(y.reshape(1, 1, 3584), dtype=x.dtype))
            x = r + layer.mlp(layer.post_attention_layernorm(r))
            mx.eval(x)
        last = int(mx.argmax(model.lm_head(model.model.norm(x))[0, 0]).item())
        ids.append(last)
        if last in STOP:
            break
    return ids, tail


def sample(model, bank, last):
    output = []
    rows = 0
    while len(output) < LIMIT:
        ids, tail = propose(model, bank, last, 1)
        rows += bank.size + 1
        bank.push(tail[:, :, :, 0])
        last = ids[0]
        output.append(last)
        if last in STOP:
            break
    return dict(generated=output, moves=bank.moves, rows=rows)


def speculative(model, bank, last, full, cap):
    output = []
    rounds = []
    while len(output) < LIMIT:
        b = min(cap, LIMIT - len(output))
        proposal, _ = propose(model, bank, last, b - 1)
        evaluated = len(proposal)
        if proposal and proposal[-1] in STOP:
            proposal.pop()
        pos = bank.n
        predicted, staged = verify(model, [last] + proposal, full, pos)
        emitted = accept(proposal, predicted, STOP)
        count = len(emitted)
        for i, (k, v) in enumerate(staged):
            full[i, :, 0, pos : pos + count] = k[:, :count]
            full[i, :, 1, pos : pos + count] = v[:, :count]
        for t in range(count):
            bank.push(full[:, :, :, pos + t])
        rounds.append([pos, bank.size if pos >= bank.capacity else pos, evaluated, len(proposal) + 1, count])
        output.extend(emitted)
        last = output[-1]
        if last in STOP:
            break
    return dict(generated=output, moves=bank.moves, rounds=rounds)


def run(model, tok, source, n, case, seed):
    tokens, cache = prefix(model, source, n, CASES[case], tok)
    pos = len(tokens) - 1
    horizon = pos + LIMIT
    full = np.empty((28, 4, 2, horizon, 128), dtype=np.float16)
    for i, c in enumerate(cache):
        full[i, :, 0, :pos] = np.array(c.keys[0, :, :pos])
        full[i, :, 1, :pos] = np.array(c.values[0, :, :pos])
    del cache
    mx.clear_cache()

    def build():
        idx = Rolling((28, 4, 2, 128), horizon, seed)
        idx.load(full[:, :, :, :pos])
        return idx

    bank = build()
    sparse = sample(model, bank, tokens[-1])
    capacity = bank.capacity
    del bank
    cap = max(2, int(n**0.5) // 4)
    checked_output = speculative(model, build(), tokens[-1], full, cap)
    print(n, case, len(sparse["generated"]), len(checked_output["rounds"]), flush=True, file=sys.stderr)
    return dict(n=n, case=case, seed=seed, capacity=capacity, cap=cap, pos=pos, sparse=sparse, verified=checked_output)


if __name__ == "__main__":
    model, tok = checked(Path(sys.argv[1]))
    for n in (1024, 4096, 16384):
        for name in ("repeat", "copy", "explain"):
            print(json.dumps(run(model, tok, Path(sys.argv[2]), n, name, 1051), separators=(",", ":")), flush=True)
            mx.clear_cache()
