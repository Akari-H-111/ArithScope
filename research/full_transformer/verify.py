"""Validate the downloaded L4 report and recompute complete-decoder comparisons."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from research.full_transformer.bundle import build

HERE = Path(__file__).resolve().parent
DIGEST = "d103ddd96de6b099605ad32093af8e8905f29afc05e643fdc6549c8b9dcf3781"
BUNDLE = "85ef16db5383d75cbc75e89cef50167eec718e0dbddaade7e9498a68f26ac6fc"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def analyze():
    raw = (HERE / "l4.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "FULL_PASS mismatch")
    require(BUNDLE in build(), "different benchmark sources")
    doc = json.loads(raw)
    cfg = json.loads((HERE / "protocol.json").read_text())
    require(doc["protocol"] == cfg and doc["gpu"] == "NVIDIA L4", "protocol or GPU")
    require(doc["metrics"] == ["event_ms", "wall_ns", "extra_peak_bytes"], "units")
    grid = [(s, seed, n) for s in cfg["shapes"] for seed in cfg["seeds"] for n in cfg["lengths"]]
    rows = doc["runs"]
    require([(r["shape"], r["seed"], r["n"]) for r in rows] == grid, "grid")
    require(len(set(x["weights"] for x in rows)) == 4, "weight hashes")
    arms = cfg["arms"]
    bound = json.loads((HERE.parent / "integer_evidence/minimax.json").read_text())["proof"]
    for r in rows:
        same = [s for s in rows if s["seed"] == r["seed"] and s["shape"] == r["shape"]]
        require(all(s["weights"] == r["weights"] for s in same) and math.isfinite(r["loss"]), "training")
        require(0 <= r["head_l2"] <= float(bound["rational_primal_relative_upper"]) + cfg["head_norm_slack"], "head")
        require(0 <= r["changed"] <= r["n"] and 0 <= r["logit_shift"] < math.inf, "logits")
        require(r["state_bytes"] == 80 * cfg["vocab"] * 8, "state")
        for k in ("regular", "sorted", "minimax"):
            limit = cfg["surrogate_logit_atol" if k == "minimax" else "count_logit_atol"]
            require(0 <= r["errors"][k] <= limit, "comparison")
        require(len(r["times"]) == len(arms), "rotations")
        for i, sample in enumerate(r["times"]):
            require(list(sample) == arms[i:] + arms[:i], "call order")
            for metrics in sample.values():
                require(len(metrics) == 3 and all(0 < m < math.inf for m in metrics), "timings")

    summary = []
    for shape in cfg["shapes"]:
        for n in cfg["lengths"]:
            subset = [r for r in rows if r["shape"] == shape and r["n"] == n]
            samples = [s for r in subset for s in r["times"]]
            event = {a: median(s[a][0] for s in samples) for a in arms}
            wall = {a: median(s[a][1] for s in samples) / 1e6 for a in arms}
            peak = {a: max(s[a][2] for s in samples) for a in arms}
            ratios = {}
            for a, b in (("dense", "regular"), ("sorted", "regular"), ("target", "minimax"),
                         ("surrogate", "minimax"), ("backbone", "minimax")):
                ratios[a + "_over_" + b] = dict(event=event[a] / event[b], wall=wall[a] / wall[b],
                                                faster_pairs=sum(s[a][0] > s[b][0] for s in samples))
            summary.append(dict(shape=shape, n=n, samples=len(samples), event_ms=event,
                                wall_ms=wall, peak_bytes=peak, ratios=ratios))
    return dict(sha256=DIGEST, source_bundle=BUNDLE, timings=len(rows) * len(arms)**2,
                token_positions=sum(r["n"] for r in rows), changed=sum(r["changed"] for r in rows),
                head_error=max(r["head_l2"] for r in rows), logit_shift=max(r["logit_shift"] for r in rows),
                errors={k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]}, rows=summary)


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
