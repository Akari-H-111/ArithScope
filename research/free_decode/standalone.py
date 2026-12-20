"""Check turnover beyond the recent ring with no dense cache in the generation loop."""

import gc
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np

from experiments.online_decode import Rolling
from research.free_decode.qwen import CASES, STOP, prefix
from research.free_decode.rolling import propose
from research.shared_prefix.capture import checked

LIMIT = 128


def begin(model, tok, source, case, seed):
    tokens, cache = prefix(model, source, 1024, CASES[case], tok)
    n = len(tokens) - 1
    bank = Rolling((28, 4, 2, 128), n + LIMIT, seed)
    # No archive or views survive this function. Copy one token into the ring at a time.
    history = np.empty((28, 4, 2, n, 128), dtype=np.float16)
    for i, c in enumerate(cache):
        history[i, :, 0] = np.array(c.keys[0, :, :n])
        history[i, :, 1] = np.array(c.values[0, :, :n])
    for t in range(n):
        bank.push(history[:, :, :, t])
    return tokens[-1], bank


def decode(model, seed, bank):
    n = bank.n
    moves = bank.moves
    output = []
    late = 0
    while len(output) < LIMIT:
        emitted, tail = propose(model, bank, seed, 1)
        before = bank.moves
        bank.push(tail[:, :, :, 0])
        if len(output) > bank.recent:
            late += bank.moves - before
        seed = emitted[0]
        output.append(seed)
        if seed in STOP:
            break
    return dict(
        pos=n,
        tokens=output,
        capacity=bank.capacity,
        recent=bank.recent,
        displaced=max(0, len(output) - bank.recent - 1),
        sampled_generated=late,
        moves=bank.moves - moves,
        storage=bank.data.nbytes,
    )


def native(model, tok, source, case):
    tokens, cache = prefix(model, source, 1024, CASES[case], tok)
    out = []
    token = tokens[-1]
    for _ in range(LIMIT):
        token = int(mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]).item())
        out.append(token)
        if token in STOP:
            break
    return out


if __name__ == "__main__":
    model, tok = checked(Path(sys.argv[1]))
    source = Path(sys.argv[2])
    for case in ("repeat", "explain"):
        rows = []
        for seed in (1051, 1052, 1053):
            last, bank = begin(model, tok, source, case, seed)
            gc.collect()
            mx.clear_cache()
            rows.append(dict(seed=seed, **decode(model, last, bank)))
            del bank
            print(case, seed, len(rows[-1]["tokens"]), flush=True, file=sys.stderr)
        ref = native(model, tok, source, case)
        print(json.dumps(dict(case=case, runs=rows, native=ref), allow_nan=False, separators=(",", ":")), flush=True)
