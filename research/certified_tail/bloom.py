"""Run one complete indexed decode step per visible prefix. Audit the same heads separately."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import BloomForCausalLM
from transformers.models.bloom.modeling_bloom import build_alibi_tensor

from experiments.certified_tail import Index, decode, FRONT

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT / "protocol.json").read_text())


def check(file, expected):
    h = hashlib.sha256()
    with open(file, "rb") as source:
        for block in iter(lambda: source.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(file)


def load(root):
    for name, digest in CONFIG["files"].items():
        check(root / name, digest)
    model = BloomForCausalLM.from_pretrained(
        str(root), local_files_only=True, dtype=torch.float32, use_safetensors=True
    ).eval()
    if len(model.transformer.h) != 24 or model.config.apply_residual_connection_post_layernorm:
        raise ValueError("unexpected architecture")
    return model, Tokenizer.from_file(str(root / "tokenizer.json"))


def reference(q, k, v, slope, meta, center):
    scores = k.astype(np.float64) @ q.astype(np.float64) / 8
    scores += np.arange(len(k), dtype=np.float32) * np.float32(slope)
    z = scores - scores.max()
    weights = np.exp(z)
    vv = v.astype(np.float64)
    scale = np.linalg.norm(vv, axis=1).max()
    y = weights @ vv / weights.sum()
    shift = meta["shift"] + center @ q.astype(np.float64) / 8
    if len(k) > meta["rows"]:
        omitted = scores[FRONT : len(k) - meta["window"]]
        maximum = omitted.max()
        log_mass = maximum + np.log(np.exp(omitted - maximum).sum())
        if not log_mass <= shift + np.log(meta["extra"]) + 1e-9:
            raise ArithmeticError("upper mass violated")
    return y, scale


def reader(k, v, key, value, seen):
    def fetch(a, b):
        seen.append((a, b))
        if b <= len(k):
            return k[a:b], v[a:b]
        if b != len(k) + 1:
            raise ValueError("past current token")
        return np.concatenate([k[a:], key]), np.concatenate([v[a:], value])

    return fetch


def step(model, token, history, indices, slopes, den):
    net = model.transformer
    x = net.word_embeddings_layernorm(net.word_embeddings(token))
    trace = []
    for i, layer in enumerate(net.h):
        attn = layer.self_attention
        fused = attn.query_key_value(layer.input_layernorm(x))
        query, keys, values = (u[0, :, 0, :].numpy() for u in attn._reshape(fused))
        k, v = history[i]
        out = []
        for h, q in enumerate(query):
            # Insert the new row. History is shared read-only across trials.
            idx = indices[i][h].extend(keys[h : h + 1])
            seen = []
            fetch = reader(k[h], v[h], keys[h : h + 1], values[h : h + 1], seen)
            y, meta = decode(idx, q, slopes[h], den, fetch)
            if sum(b - a for a, b in seen) != meta["rows"] or any(
                x[1] > z[0] for x, z in zip(sorted(seen), sorted(seen)[1:])
            ):
                raise ArithmeticError("unexpected fetch")
            trace.append((i, h, q, keys[h], values[h], y, idx, meta))
            out.append(y)
        merged = torch.tensor(np.array(out), dtype=x.dtype).reshape(1, 1, -1)
        x = x + attn.dense(merged)
        x = layer.mlp(layer.post_attention_layernorm(x), x)
    return model.lm_head(net.ln_f(x))[0, 0], trace


def audit(history, slopes, trace, den):
    stats = []
    for i, h, q, kn, vn, y, index, meta in trace:
        k, v = history[i]
        target, scale = reference(q, np.vstack((k[h], kn)), np.vstack((v[h], vn)), slopes[h], meta, index.center)
        err = float(np.linalg.norm(target - y) / (scale or 1))
        if not err <= meta["bound"] + 1e-9 or not meta["bound"] <= 1 / den:
            raise ArithmeticError((err, meta))
        stats.append([meta["rows"], float(meta["bound"]), err])
    return stats


def compare(logits, dense, stats, den):
    p = torch.softmax(logits.double(), dim=0)
    ref = torch.softmax(dense.double(), dim=0)
    tv = float(0.5 * (p - ref).abs().sum())
    if not 0 <= tv <= 1:
        raise ArithmeticError("invalid logits")
    return dict(
        den=den,
        top1=bool(logits.argmax() == dense.argmax()),
        tv=tv,
        max_logit_change=float((logits - dense).abs().max()),
        heads=stats,
    )


def trial(model, token, history, indices, dense, slopes, den):
    logits, trace = step(model, token, history, indices, slopes, den)
    stats = audit(history, slopes, trace, den)
    return compare(logits, dense, stats, den)


def run(model, tok):
    slopes = build_alibi_tensor(torch.ones((1, 2)), 16, torch.float32)[:, 0, 1].tolist()
    results = []
    for tag, d in CONFIG["inputs"].items():
        check(d["file"], d["sha256"])
        ids = torch.tensor(tok.encode(Path(d["file"]).read_text(), add_special_tokens=False).ids)
        cache = None
        begin = 0
        for n in CONFIG["lengths"]:
            if n > len(ids):
                raise ValueError("input too short")
            while begin < n - 1:
                end = min(n - 1, begin + 256)
                cache = model.transformer(
                    input_ids=ids[None, begin:end], past_key_values=cache, use_cache=True
                ).past_key_values
                begin = end
            if cache.get_seq_length() != n - 1:
                raise ValueError("wrong prefix")
            history = [(a.keys[0].numpy(), a.values[0].numpy()) for a in cache.layers]
            indices = [[Index.build(rows) for rows in k] for k, _ in history]
            token = ids[None, n - 1 : n]
            # HF concatenates a new cache tensor. The frozen prefix views above retain their original length.
            dense = model(input_ids=token, past_key_values=cache, use_cache=True)
            if any(k.shape != (16, n - 1, 64) for k, _ in history):
                raise ValueError("cache mutated")
            for den in CONFIG["denominators"]:
                result = trial(model, token, history, indices, dense.logits[0, 0], slopes, den)
                results.append(dict(tag=tag, n=n, **result))
                print(
                    tag,
                    n,
                    den,
                    round(sum(x[0] for x in result["heads"]) / (384 * n), 4),
                    result["tv"],
                    flush=True,
                    file=sys.stderr,
                )
            cache = dense.past_key_values
            begin = n
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        print(json.dumps(run(*load(Path(sys.argv[1]))), allow_nan=False, separators=(",", ":")))
