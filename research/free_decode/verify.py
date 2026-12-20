"""Recompute per-token reads and free-running sequence agreement from the saved logs."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def output_stats(generated, target, stop, limit):
    for ids in (generated, target):
        check(0 < len(ids) <= limit and all(type(t) is int and 0 <= t < 152064 for t in ids), "invalid tokens")
        check(not set(ids[:-1]).intersection(stop) and (len(ids) == limit or ids[-1] in stop), "termination")
    shared = next((i for i, (x, y) in enumerate(zip(generated, target)) if x != y), min(len(generated), len(target)))
    return dict(emitted=len(generated), native_match=generated == target, common_prefix=shared)


def report():
    cfg = json.loads((ROOT / "protocol.json").read_text())
    limit = cfg["outputs"]
    ordered = [(n, c) for n in cfg["source_lengths"] for c in cfg["cases"]]
    lookup, rolling = load("lookup.jsonl"), load("rolling.jsonl")
    for rows in (lookup, rolling):
        check([(r["n"], r["case"]) for r in rows] == ordered, "missing or duplicate runs")
    totals = []
    for l, r in zip(lookup, rolling, strict=True):
        n = l["n"]
        pos = l["pos"]
        check(pos == r["pos"] and n < pos < n + 256 and l["cap"] == r["cap"] == math.isqrt(n) // 4, "input shape")
        bank = 16 + 6 * (math.isqrt(pos + limit - 1) + 1)
        check(r["capacity"] == bank and pos > bank and r["seed"] == cfg["seed"], "sketch size")
        for name, run in [("lookup", l), ("sparse", r["sparse"]), ("verified", r["verified"])]:
            stats = output_stats(run["generated"], l["native"], cfg["stops"], limit)
            emitted = stats["emitted"]
            reference = emitted * pos + emitted * (emitted + 1) // 2
            history = candidates = drafting = maintenance = turns = 0
            if name != "lookup":
                check(0 <= run["moves"] <= emitted, "replacement count")
                maintenance = run["moves"] + emitted
            if name == "sparse":
                check(run["rows"] == emitted * (bank + 1), "sparse payload")
                drafting = run["rows"]
            else:
                cursor = pos
                for entry in run["rounds"]:
                    if name == "lookup":
                        start, size, commit = entry
                    else:
                        start, sampled, steps, size, commit = entry
                        check(sampled == bank and steps in (size - 1, size) and 0 <= steps < l["cap"], "draft block")
                        drafting += steps * sampled + steps * (steps + 1) // 2
                    check(start == cursor and 1 <= commit <= size <= min(l["cap"], pos + limit - start), "causal range")
                    cursor += commit
                    history += start
                    candidates += size
                    turns += 1
                check(cursor == pos + emitted, "committed length")
            read = history + candidates + drafting + maintenance
            totals.append(
                dict(
                    n=n,
                    case=l["case"],
                    method=name,
                    **stats,
                    rounds=turns,
                    history=history,
                    staged=candidates,
                    draft=drafting,
                    maintenance=maintenance,
                    total_rows=read,
                    dense_rows=reference,
                    ratio=read / reference,
                    bytes_per_token=read * cfg["groups_per_position"] * cfg["bytes_per_pair"] / emitted,
                )
            )
    post = cfg["turnover"]
    long = load("turnover.jsonl")
    check([r["case"] for r in long] == post["cases"], "turnover coverage")
    turnover = []
    for batch in long:
        check([r["seed"] for r in batch["runs"]] == post["seeds"], "seed coverage")
        ref = batch["native"]
        for r in batch["runs"]:
            stats = output_stats(r["tokens"], ref, cfg["stops"], post["limit"])
            pos = r["pos"]
            (base,) = [l for l in lookup if l["case"] == batch["case"] and l["n"] == post["source_length"]]
            check(base["pos"] == pos and ref[:limit] == base["native"], "native reference")
            root = math.isqrt(pos + post["limit"] - 1) + 1
            check(r["capacity"] == 16 + 6 * root and r["recent"] == 2 * root, "ring")
            check(r["storage"] == 112 * 512 * r["capacity"], "storage")
            count = stats["emitted"]
            check(
                r["displaced"] == max(0, count - 2 * root - 1)
                and 0 <= r["sampled_generated"] <= min(r["displaced"], r["moves"]),
                "turnover",
            )
            check(0 <= r["moves"] <= count, "total moves")
            total = (r["capacity"] + 2) * count + r["moves"]
            turnover.append(
                dict(
                    case=batch["case"],
                    seed=r["seed"],
                    **stats,
                    displaced=r["displaced"],
                    sampled_generated=r["sampled_generated"],
                    ratio=total / (pos * count + count * (count + 1) // 2),
                )
            )
    return dict(main=totals, turnover=turnover)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
