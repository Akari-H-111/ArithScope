"""Teacher-forced decode with two distinct, evolving histories."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from .bloom import CONFIG, Index, audit, build_alibi_tensor, check, compare, load, step


def run(model, tok):
    d = CONFIG["inputs"]["math"]
    check(d["file"], d["sha256"])
    ids = torch.tensor(tok.encode(Path(d["file"]).read_text(), add_special_tokens=False).ids)
    slopes = build_alibi_tensor(torch.ones((1, 2)), 16, torch.float32)[:, 0, 1].tolist()
    begin = 4096
    steps = 8
    den = 100
    cache = None
    for a in range(0, begin, 256):
        cache = model.transformer(
            input_ids=ids[None, a : a + 256], past_key_values=cache, use_cache=True
        ).past_key_values
    slots = np.empty((24, 2, 16, begin + steps, 64), dtype=np.float32)
    for i, a in enumerate(cache.layers):
        slots[i, 0, :, :begin] = a.keys[0].numpy()
        slots[i, 1, :, :begin] = a.values[0].numpy()
    indices = [[Index.build(rows[:begin]) for rows in k] for k, v in slots]
    results = []
    for pos in range(begin, begin + steps):
        token = ids[None, pos : pos + 1]
        history = [(k[:, :pos], v[:, :pos]) for k, v in slots]
        logits, trace = step(model, token, history, indices, slopes, den)
        stats = audit(history, slopes, trace, den)
        for i, h, _q, key, value, _y, index, _meta in trace:
            slots[i, 0, h, pos] = key
            slots[i, 1, h, pos] = value
            indices[i][h] = index
        dense = model(input_ids=token, past_key_values=cache, use_cache=True)
        cache = dense.past_key_values
        if cache.get_seq_length() != pos + 1:
            raise ArithmeticError("incorrect dense reference length")
        r = compare(logits, dense.logits[0, 0], stats, den)
        results.append(dict(tag="stream", n=pos + 1, **r))
        print(pos + 1, r["tv"], r["top1"], file=sys.stderr, flush=True)
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        print(json.dumps(run(*load(Path(sys.argv[1]))), allow_nan=False, separators=(",", ":")))
