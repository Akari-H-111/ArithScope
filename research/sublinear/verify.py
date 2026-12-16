"""Check saved tables without the private tensors or the planner."""

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).parent


def check(ok, context):
    if not ok:
        raise ValueError(context)


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def coverage(rows, fields, expected):
    keys = [tuple(r[k] for k in fields) for r in rows]
    check(len(keys) == len(set(keys)) and set(keys) == set(expected), fields)


def bins(n, d):
    a = 0
    count = 0
    while a < n:
        b = min(n, max(a + 1, d * a // (d - 1)))
        check(b == a + 1 or (d - 1) * b <= d * a, (a, b))
        a = b
        count += 1
    return count


def main():
    cfg = load("protocol")
    dens, layouts = cfg["denominators"], cfg["layouts"]
    boxes = load("boxes")
    synthetic = load("synthetic")
    coverage(
        boxes,
        ("n", "layer", "group", "den", "layout"),
        itertools.product(cfg["lengths"], cfg["layers"], range(4), dens, layouts),
    )
    coverage(
        synthetic, ("n", "kind"), itertools.product([4**i for i in range(4, 9)], ("smooth", "spike", "alternating"))
    )
    for r in boxes + synthetic:
        n = r["n"]
        nodes = 2 * (n // cfg["page"]) - 1
        check(r["metadata"] == 1536 * nodes and 0 <= r["sums"] <= r["boxes"] <= nodes, r)
        check(0 <= r["values"] <= r["keys"] <= n and 0 <= r["max_error"] <= 1 / r["den"] + 1e-9, r)
        check(r["payload"] == 512 * r["boxes"] + 1024 * r["sums"] + 256 * (r["keys"] + r["values"]), r)
        check(len(r["head_keys"]) == cfg["heads_per_group"], r)
        for k, b, c in zip(r["head_keys"], r["merged"], r["dropped"], strict=True):
            check(0 <= k <= r["keys"] and 0 <= b <= n - k and 0 <= n - b - c <= min(k, r["values"]), r)
    baseline = load("../omission/summary")
    summary = {}
    summary["boxes"] = []
    for den, layout in itertools.product(dens, layouts):
        group = [r for r in boxes if r["den"] == den and r["layout"] == layout]
        (ref,) = [r for r in baseline if r["study"] == "refined" and r["bits"] == 8 and r["denominator"] == den]
        check(ref["rows"] == sum(r["n"] for r in group), ref)
        summary["boxes"].append(
            dict(
                den=den,
                layout=layout,
                groups=len(group),
                groups_skipping_keys=sum(r["keys"] < r["n"] for r in group),
                heads_skipping_keys=sum(k < r["n"] for r in group for k in r["head_keys"]),
                keys=sum(r["keys"] for r in group),
                values=sum(r["values"] for r in group),
                dense=ref["dense"],
                high8_refined=ref["logical"],
                payload=sum(r["payload"] for r in group),
                max_error=max(r["max_error"] for r in group),
            )
        )
    rays = load("rays")
    coverage(
        rays,
        ("n", "layer", "head", "den"),
        itertools.product(cfg["lengths"][1:], range(len(cfg["layers"])), range(28), dens),
    )
    for r in rays:
        check(r["stored"] == 2 * r["records"] == 2 * bins(r["n"], r["den"]), r)
        check(0 <= r["estimated"] <= 1 / r["den"] + 1e-12 and 0 <= r["projected_error"] <= r["estimated"] + 1e-9, r)
        check(r["estimated"] <= r["bound"] <= r["estimated"] + 2 and 0 <= r["original_error"] <= r["bound"] + 1e-9, r)
        check(r["accept"] is (r["bound"] <= 1 / r["den"]), r)
    summary["rays"] = []
    for den in dens:
        group = [r for r in rays if r["den"] == den]
        summary["rays"].append(
            dict(
                den=den,
                tests=len(group),
                accepted=sum(r["accept"] for r in group),
                max_records=max(r["records"] for r in group),
                max_projected_error=max(r["projected_error"] for r in group),
                max_original_error=max(r["original_error"] for r in group),
            )
        )
    examples = load("lowrank")
    coverage(examples, ("d", "n", "queries"), [(1, 65536, 65), (2, 64, 128), (3, 7, 65)])
    for r in examples:
        cuts, count, bound, error = r["maxima"]
        check(0 <= cuts <= r["planes"] and count == bins(r["n"], 10) and r["stored"] == r["cells"] * count, r)
        check(0 <= bound <= 0.1 + 1e-12 and 0 <= error <= bound + 1e-9, r)
    stream = load("stream")
    coverage(stream, ("n",), [(2**i - j,) for i in range(8, 15) for j in (1, 0)])
    for r in stream:
        n = r["n"]
        check(r["records"] == sum(bins(1 << i, 10) for i in range(n.bit_length()) if (n >> i) & 1), r)
        check(r["stored"] == 2 * r["records"] and 0 <= r["max_error"] <= 0.1 + 1e-9, r)
        check(r["rebuilt_last"] == n & -n and r["rebuilt_total"] == sum(i & -i for i in range(1, n + 1)), r)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
