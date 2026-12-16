import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.omit_kv import attend, pack, recover, endpoints, scores, GRID, norm_codes
from research.crt_content.replay import PIN

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text())


def run(q, k, v, bits, denom, codes=None):
    plane, low = pack(k, bits)
    log = []

    def gather(name, data):
        def fetch(ids):
            if np.any(ids < 0) or np.any(ids >= len(k)) or np.any(np.diff(ids) <= 0):
                raise ValueError("invalid IDs")
            log.append((name, ids.copy()))
            return data[ids]

        return fetch

    result = attend(q, plane, gather("K", low), gather("V", v), denom, codes)
    s, t = result.keys, result.values
    if bits == 16:
        assert np.array_equal(s, np.arange(len(k))) and len(log) == 1
    else:
        assert len(log) == 2 and log[0][0] == "K" and np.array_equal(log[0][1], s)
        assert np.array_equal(recover(plane[s], low[s]), k[s])
    assert log[-1][0] == "V" and np.array_equal(log[-1][1], t) and np.isin(t, s).all()

    # Offline audit only, after the fetch log has been sealed.
    z = q.astype(float) @ k.astype(float).T / np.sqrt(128)
    lo, hi = scores(q, *endpoints(plane))
    assert (lo / GRID <= z).all() and (z <= hi / GRID).all()
    w = np.exp(z - z.max(1, keepdims=True))
    target = w @ v.astype(float) / w.sum(1, keepdims=True)
    cap = np.linalg.norm(v.astype(float), axis=1).max()
    err = np.linalg.norm(target - result.output, axis=1) / cap
    bound = (result.upper + result.dropped) / (result.refined + result.upper)
    assert np.all(np.isfinite(err)) and np.all(err <= bound + 1e-9) and np.all(bound <= 1 / denom)
    metadata = len(k) + 16 if codes is not None else 0
    high_cost = plane.nbytes
    low_cost = low.shape[1] * len(s)
    low_lines = len(np.unique(s // (128 // low.shape[1]))) * 128 if low.shape[1] else 0
    h = hashlib.sha256()
    for ids in (s, t):
        h.update(np.array([len(ids), *ids], dtype="<i4").tobytes())
    return dict(
        n=len(k),
        bits=bits,
        denominator=denom,
        refined=len(s),
        values=len(t),
        logical=metadata + high_cost + low_cost + 256 * len(t),
        aligned=128 * ((metadata + 127) // 128) + high_cost + low_lines + 256 * len(t),
        max_error=float(err.max()),
        max_bound=float(bound.max()),
        ids_sha256=h.hexdigest(),
    )


def replay(path, refine=False):
    with open(path, "rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != PIN:
            raise ValueError("capture mismatch")
        fp.seek(0)
        with np.load(fp, allow_pickle=False) as data:
            q, k, v = (data[x] for x in ("q", "k", "v"))
            assert list(data["layers"]) == CFG["layers"] and list(data["probes"]) == list(range(1023, 16384, 1024))
    results = []
    for i, layer in enumerate(CFG["layers"]):
        for n in CFG["lengths"]:
            for j in range(4):
                codes = norm_codes(v[i, j, :n])[0] if refine else None
                for bits in (16, 8, 12):
                    for den in CFG["denominators"]:
                        row = run(q[i, n // 1024 - 1, 7 * j : 7 * j + 7], k[i, j, :n], v[i, j, :n], bits, den, codes)
                        results.append(dict(layer=layer, group=j, **row))
        print("layer", layer, file=sys.stderr, flush=True)
    return results


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1], "--refine" in sys.argv), indent=2, allow_nan=False))
