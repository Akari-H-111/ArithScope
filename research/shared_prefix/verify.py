"""Offline audit of paired branch coverage and logical query payloads."""

from pathlib import Path
from itertools import product
import math
import json

ROOT = Path(__file__).parent


def require(ok, key):
    if not ok:
        raise ValueError(key)


def report():
    cfg = json.loads((ROOT / "protocol.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "results.jsonl").read_text().splitlines()]
    cases = [(r["n"], r["branch"], r["rank"], r["den"]) for r in rows]
    expected = [(n, *arm) for n, arm in product(cfg["lengths"], cfg["arms"])]
    require(cases == expected, "coverage")
    summary = []
    dense_controls = {}
    for r in rows:
        n = r["n"]
        rank = r["rank"]
        size = 16 + 7 * 8 * (3 * 128 + 5 + 257 * rank)
        require(size == r["summary_bytes"], "summary storage")
        require(len(r["groups"]) == 112, "group count")
        for count, bound, err, distance in r["groups"]:
            require(count in (0, n) and 0 <= err <= bound + 1e-9 and 0 <= bound <= 1 / r["den"], "certificate")
            require(count == 0 or bound == 0, "fallback")
            require(0 <= distance and math.isfinite(distance), "distance")
        for a in ("tv", "matched_tv", "numeric_tv"):
            require(0 <= r[a] <= 1, a)
        require(type(r["top1"]) is bool and type(r["matched_top1"]) is bool, "top1")
        require(
            abs(r["matched_tv"] - r["numeric_tv"]) - 1e-12 <= r["tv"] <= r["matched_tv"] + r["numeric_tv"] + 1e-12, "TV"
        )
        require(dense_controls.setdefault((n, r["branch"]), r["numeric_tv"]) == r["numeric_tv"], "matched path")
        skips = sum(g[0] == 0 for g in r["groups"])
        hits = sum(g[0] == 0 and g[3] > 0 for g in r["groups"])
        dense = 112 * (n + cfg["suffix_length"]) * 512
        charged = 112 * (size + 512 * cfg["suffix_length"]) + (112 - skips) * n * 512
        savings = dense - charged
        summary.append(
            dict(
                n=n,
                branch=r["branch"],
                rank=rank,
                den=r["den"],
                groups_skipped=skips,
                skips_with_query_change=hits,
                all_groups_by_layer=sum(all(g[0] == 0 for g in r["groups"][i : i + 4]) for i in range(0, 112, 4)),
                index_bytes=112 * size,
                logical_bytes=charged,
                dense_bytes=dense,
                fraction=charged / dense,
                build_only_break_even=math.ceil(112 * n * 512 / savings) if savings > 0 else None,
                max_bound=max(g[1] for g in r["groups"]),
                max_error=max(g[2] for g in r["groups"]),
                tv=r["tv"],
                matched_tv=r["matched_tv"],
                numeric_tv=r["numeric_tv"],
                top1=r["top1"],
                matched_top1=r["matched_top1"],
            )
        )
    receipts = json.loads((ROOT / "isolated.json").read_text())
    require([r["name"] for r in receipts] == ["1024-8", "4096-8", "8192-8", "16384-8", "4096-32"], "isolated coverage")
    for record in receipts:
        n, rank = map(int, record["name"].split("-"))
        (ref,) = [
            s
            for s in summary
            if s["branch"] == "edit" and s["n"] == n and s["rank"] == rank and s["den"] == (10 if rank == 8 else 100)
        ]
        require(record["groups"] == ref["groups_skipped"] == 112, "isolated count")
        require(
            abs(record["worst_bound"] - ref["max_bound"]) < 1e-11 and abs(record["tv"] - ref["tv"]) < 1e-10,
            "isolated result",
        )
    variants = [json.loads(line) for line in (ROOT / "stress.jsonl").read_text().splitlines()]
    edits = [
        ("7", "9"),
        ("mathematical", "scientific"),
        ("result", "claim"),
        ("one", "two"),
        ("why", "that"),
        ("Answer", "Summary"),
        ("mathematical result", "open question"),
    ]
    require([(r["old"], r["new"]) for r in variants] == edits, "edits")
    (ref,) = [s for s in summary if s["branch"] == "edit" and s["n"] == 16384 and s["rank"] == 8]
    stress = []
    for r in variants:
        g = r["groups"]
        require(len(g) == 112 and 0 <= r["tv"] <= 1 and type(r["top1"]) is bool, "stress")
        for count, bound, error, delta in g:
            require(
                count in (0, 16384)
                and 0 <= bound <= 0.1
                and 0 <= error <= bound + 1e-9
                and 0 <= delta
                and math.isfinite(delta),
                "stress certificate",
            )
            require(count == 0 or bound == 0, "stress fallback")
        charged = ref["index_bytes"] + 112 * 512 * 28 + 512 * sum(a[0] for a in g)
        stress.append(
            dict(
                old=r["old"],
                new=r["new"],
                groups_skipped=sum(a[0] == 0 for a in g),
                fraction=charged / ref["dense_bytes"],
                max_error=max(a[2] for a in g),
                tv=r["tv"],
                top1=r["top1"],
            )
        )
    return dict(main=summary, stress=stress)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
