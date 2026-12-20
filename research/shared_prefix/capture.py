"""Freeze dense Qwen branches. The indexed decoder never gets the test queries."""

import hashlib
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import qwen2
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

LENGTHS = (1024, 4096, 8192, 16384)
TEXT = "The reference number is {}.\nUsing the passage above, identify the main mathematical result and give one reason why the proof works.\nAnswer{}"
BRANCHES = {"anchor": ("7", ":"), "edit": ("8", ":"), "change": ("8", "?")}


def checked(root, check_text=True):
    for file, digest in [
        (root / "model.safetensors", "86110f368236b53cf4c2336f991a85703b17bcc60bb75f292b4002ec0219f071"),
        (root / "config.json", "1661a349986919d13820d3981623776138d50783d13e247cdc5b075a22b62698"),
        (root / "tokenizer.json", "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"),
        (Path("docs/MATH.md"), "b09a1847db37d1c8b381b168a2c77620bbc0910e0bb6be0fae0755a41c110ce1"),
    ]:
        if not check_text and file == Path("docs/MATH.md"):
            continue
        h = hashlib.sha256()
        with file.open("rb") as f:
            for piece in iter(lambda: f.read(1 << 22), b""):
                h.update(piece)
        if h.hexdigest() != digest:
            raise ValueError(file)
    model, _ = load(str(root))
    if len(model.layers) != 28 or model.args.num_key_value_heads != 4 or model.args.num_attention_heads != 28:
        raise ValueError("wrong architecture")
    return model, Tokenizer.from_file(str(root / "tokenizer.json"))


def evaluate(model, ids, cache):
    y = model.model(mx.array([ids]), cache=cache)
    mx.eval(y, *[a for c in cache for a in (c.keys, c.values)])


def run(model, tok, out):
    ids = tok.encode(Path("docs/MATH.md").read_text(), add_special_tokens=False).ids
    history = [KVCache() for _ in model.layers]
    print("device", mx.default_device(), len(ids), flush=True)
    for begin in range(0, max(LENGTHS), 256):
        n = begin + 256
        evaluate(model, ids[begin:n], history)
        if n % 1024 == 0:
            print("prefill", n, history[0].keys.dtype, flush=True)
        if n not in LENGTHS:
            continue
        if any(c.offset != n or c.keys.dtype != mx.float16 for c in history):
            raise ValueError("bad prefix")
        for name, args in BRANCHES.items():
            tail = tok.encode(TEXT.format(*args), add_special_tokens=False).ids
            if len(tail) != 28:
                raise ValueError("unexpected tokenizer")
            cache = [KVCache() for _ in history]
            for c, h in zip(cache, history, strict=True):
                c.state = h.state
            evaluate(model, tail[:-1], cache)
            old = qwen2.scaled_dot_product_attention
            queries = []

            def tap(q, k, v, queries=queries, old=old, **kwargs):
                queries.append(q)
                return old(q, k, v, **kwargs)

            try:
                qwen2.scaled_dot_product_attention = tap
                logits = model(mx.array([[tail[-1]]]), cache=cache)
                mx.eval(logits, *queries)
            finally:
                qwen2.scaled_dot_product_attention = old
            if len(queries) != 28 or any(c.offset != n + 28 for c in cache):
                raise ArithmeticError("incomplete capture")
            np.savez(
                out / f"{n}-{name}.npz",
                q=np.array(mx.stack(queries))[:, 0, :, 0, :],
                k=np.stack([np.array(c.keys[0, :, n : n + 27]) for c in cache]),
                v=np.stack([np.array(c.values[0, :, n : n + 27]) for c in cache]),
                last=tail[-1],
                logits=np.array(logits[0, 0]),
            )
            print(n, name, flush=True)
            del cache
        if n == max(LENGTHS):
            for key in ("keys", "values"):
                a = np.lib.format.open_memmap(out / (key + ".npy"), mode="w+", dtype=np.float16, shape=(28, 4, n, 128))
                for i, c in enumerate(history):
                    a[i] = np.array(getattr(c, key)[0, :, :n])
                a.flush()
                del a
        mx.clear_cache()


if __name__ == "__main__":
    run(*checked(Path(sys.argv[1])), Path(sys.argv[2]))
