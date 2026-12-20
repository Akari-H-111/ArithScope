"""Recalculate the payload and error tables from the saved per-head records."""

from itertools import product
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def grid(rows, keys, expected):
    ids = [tuple(r[k] for k in keys) for r in rows]
    check(len(ids) == len(set(ids)) and set(ids) == set(expected), keys)


def inspect(rows, m):
    for r in rows:
        check(len(r["heads"]) == m, "wrong head count")
        for count, bound, error in r["heads"]:
            check(0 < count <= r["n"] and 0 <= bound <= 1 / r["den"] and 0 <= error <= bound + 1e-9, "invalid bound")
            check(count < r["n"] or bound == 0, "nonzero bound on dense fallback")
        if m == 384:
            check(0 <= r["tv"] <= 1 and math.isfinite(r["max_logit_change"]) and type(r["top1"]) is bool, "output")
        else:
            check(max(h[0] for h in r["heads"]) <= r["union"] <= min(r["n"], sum(h[0] for h in r["heads"])), "union")
            check(r["stored"] == 1024 + 15 * 7 * (1024 + 512 * 12 + 8) + 15 * 8 + 48, "index")
            check(r["metadata"] == 1024 + 7 * (1024 + 512 * 4 + 8) + 56, "query")
            check(r["products"] == 7 * sum(min(r["n"], i * 1024) for i in range(2, 17)), "updates")


def totals(group):
    head_count = sum(len(r["heads"]) for r in group)
    dense = sum(384 * r["n"] * 512 for r in group)
    kept = sum(h[0] * 512 for r in group for h in r["heads"])
    return dict(
        steps=len(group),
        head_count=head_count,
        full_reads=sum(h[0] == r["n"] for r in group for h in r["heads"]),
        kv=kept,
        metadata=528 * head_count,
        dense=dense,
        ratio=(kept + 528 * head_count) / dense,
        max_error=max(h[2] for r in group for h in r["heads"]),
        max_tv=max(r["tv"] for r in group),
        top1_matches=sum(r["top1"] for r in group),
    )


def report():
    static, stream, groups = map(read, ["bloom", "stream", "qwen"])
    cfg = read("protocol")
    grid(static, ("tag", "n", "den"), product(cfg["inputs"], cfg["lengths"], cfg["denominators"]))
    grid(stream, ("tag", "n", "den"), product(["stream"], range(4097, 4105), [100]))
    grid(
        groups,
        ("layer", "group", "rotated", "n", "den"),
        product([0, 7, 14, 21, 27], range(4), [True, False], range(2048, 16385, 1024), [10, 100]),
    )
    inspect(static + stream, 384)
    inspect(groups, 7)
    result = dict(bloom=[], stream=totals(stream), qwen=[])
    for den in (10, 100):
        for n in cfg["lengths"]:
            group = [r for r in static if r["n"] == n and r["den"] == den]
            result["bloom"].append(dict(n=n, den=den, **totals(group)))
        for flag in (True, False):
            group = [r for r in groups if r["rotated"] == flag and r["den"] == den]
            passed = [
                [r["layer"], 7 * r["group"] + i, r["n"], h[0]]
                for r in group
                for i, h in enumerate(r["heads"])
                if h[0] < r["n"]
            ]
            result["qwen"].append(
                dict(
                    rotated=flag,
                    den=den,
                    tests=7 * len(group),
                    successes=len(passed),
                    passed=passed,
                    max_error=max(h[2] for r in group for h in r["heads"]),
                    groups_skipping=sum(r["union"] < r["n"] for r in group),
                    sum_of_head_rows=sum(h[0] for r in group for h in r["heads"]),
                    union_rows=sum(r["union"] for r in group),
                    dense_rows=sum(r["n"] for r in group),
                    index_bytes_per_group=group[0]["stored"],
                    query_bytes_per_group=group[0]["metadata"],
                    build_dots_per_group=max(r["products"] for r in group),
                )
            )
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
