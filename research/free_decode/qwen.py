"""Greedy Qwen generation with online GQA summaries and a causal proposal stream."""

from pathlib import Path
import sys
import json

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from experiments.online_decode import Continuations, accept, verify_attention
from research.shared_prefix.capture import checked, evaluate

CASES = {
    "explain": "Explain the main topic of the notes above in English in one paragraph.",
    "repeat": "Write the exact sequence red blue green yellow at least 20 times in a row, separated by spaces. Just give the sequence.",
    "copy": "Copy the following line twice, verbatim, without commentary.\nThe river was narrow and clear. The hill was steep and green. We walked slowly to the bridge.",
}
TAIL = "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
STOP = {151643, 151645}
LIMIT = 32


def prefix(model, source, n, instruction, tok):
    K, V = [np.load(source / (part + ".npy"), mmap_mode="r") for part in ("keys", "values")]
    tokens = tok.encode(Path("docs/MATH.md").read_text(), add_special_tokens=False).ids[:n]
    tail = tok.encode(TAIL.format(instruction), add_special_tokens=False).ids
    cache = [KVCache() for _ in model.layers]
    for i, item in enumerate(cache):
        item.state = mx.array(K[i, None, :, :n]), mx.array(V[i, None, :, :n]), n
    evaluate(model, tail[:-1], cache)
    return tokens + tail, cache


def native(model, seed, cache):
    branch = [KVCache() for _ in cache]
    for src, dst in zip(cache, branch, strict=True):
        dst.state = src.state
    out = []
    for _ in range(LIMIT):
        seed = int(mx.argmax(model(mx.array([[seed]]), cache=branch)[0, -1]).item())
        out.append(seed)
        if seed in STOP:
            break
    return out


def project(layer, x, start):
    attn = layer.self_attn
    h = layer.input_layernorm(x)

    def reshape(y, n):
        return y.reshape(1, -1, n, 128).transpose(0, 2, 1, 3)

    q = attn.rope(reshape(attn.q_proj(h), 28), offset=start)
    k = attn.rope(reshape(attn.k_proj(h), 4), offset=start)
    v = reshape(attn.v_proj(h), 4)
    mx.eval(q, k, v)
    return np.array(q[0]), np.array(k[0]), np.array(v[0])


def reader(pair, account):
    def read(a, b):
        if a != account[0] or b <= a:
            raise ArithmeticError("missing or repeated page")
        account[0] = b
        return pair[0, a:b], pair[1, a:b]

    return read


def verify(model, seq, store, pos):
    x = model.model.embed_tokens(mx.array([seq]))
    draft = []
    for i, layer in enumerate(model.layers):
        q, k, v = project(layer, x, pos)
        draft.append((k, v))
        groups = []
        for j in range(4):
            account = [0]
            fetch = reader(store[i, j], account)
            y = verify_attention(q[7 * j : 7 * j + 7], k[j], v[j], pos, fetch, page=1024)
            if account[0] != pos:
                raise ArithmeticError("coverage")
            groups.append(y)
        y = np.concatenate(groups, axis=0).transpose(1, 0, 2).reshape(1, len(seq), 3584)
        r = x + layer.self_attn.o_proj(mx.array(y, dtype=x.dtype))
        x = r + layer.mlp(layer.post_attention_layernorm(r))
        mx.eval(x)
    logits = model.lm_head(model.model.norm(x))[0]
    choices = np.array(mx.argmax(logits, axis=-1)).tolist()
    return choices, draft


def generate(model, store, tokens, cap):
    pos = len(tokens) - 1
    history = Continuations(tokens)
    out = []
    log = []
    while len(out) < LIMIT:
        proposal = history.draft(min(cap, LIMIT - len(out)) - 1)
        seq = [history.tokens[-1]] + proposal
        predicted, staged = verify(model, seq, store, pos)
        emit = accept(proposal, predicted, STOP)
        count = len(emit)
        for i, (k, v) in enumerate(staged):
            store[i, :, 0, pos : pos + count] = k[:, :count]
            store[i, :, 1, pos : pos + count] = v[:, :count]
        log.append([pos, len(seq), count])
        for t in emit:
            history.push(t)
        out.extend(emit)
        pos += count
        if out[-1] in STOP:
            break
    return out, log


def run(model, tok, source, n, case, cap):
    tokens, cache = prefix(model, source, n, CASES[case], tok)
    pos = len(tokens) - 1
    target = native(model, tokens[-1], cache)
    store = np.empty((28, 4, 2, pos + LIMIT, 128), dtype=np.float16)
    for i, c in enumerate(cache):
        if c.offset != pos:
            raise ArithmeticError("state changed")
        store[i, :, 0, :pos] = np.array(c.keys[0, :, :pos])
        store[i, :, 1, :pos] = np.array(c.values[0, :, :pos])
    del cache
    mx.clear_cache()
    out, log = generate(model, store, tokens, cap)
    print("measured", n, case, cap, len(out), len(log), out == target, flush=True, file=sys.stderr)
    return dict(n=n, case=case, cap=cap, pos=pos, generated=out, native=target, rounds=log)


if __name__ == "__main__":
    model, tok = checked(Path(sys.argv[1]))
    for n in (1024, 4096, 16384):
        for name in ("repeat", "copy", "explain"):
            row = run(model, tok, Path(sys.argv[2]), n, name, int(n**0.5) // 4)
            print(json.dumps(row, separators=(",", ":")), flush=True)
            mx.clear_cache()
