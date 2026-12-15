"""Run python -BS -m research.integer_evidence.verify from the repository root."""

import json
import statistics
import subprocess
import sys
from pathlib import Path

from research.integer_evidence.minimax import require, verify

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def benchmark(filename, cfg):
    doc = read(filename)
    arms = cfg["arms"]
    rows = doc["rows"]
    require([(r["n"], r["seed"]) for r in rows] ==
            [(n, seed) for n in cfg["lengths"] for seed in cfg["seeds"]], "wrong input grid")
    for r in rows:
        require(set(r["max_abs"]) == set(arms), "incomplete error data")
        require(all(0 <= x <= cfg["max_absolute"] for x in r["max_abs"].values()), "error gate")
        require(len(r["times_ns"]) == len(arms), "timing repetitions")
        for k, sample in enumerate(r["times_ns"]):
            require(list(sample) == arms[k:] + arms[:k] and min(sample.values()) > 0, "invalid timing data")
        for arm, size in r["persistent_bytes"].items():
            width = 136 if arm in ("sorted", "divisor") else 80
            require(size == cfg["batch"] * cfg["vocab"] * width * 8, "state size")
    for n in cfg["lengths"]:
        for a in arms:
            value = statistics.median(t[a] for r in rows if r["n"] == n for t in r["times_ns"])
            require(value == doc["median_ns"][str(n)][a], "median")
    print(filename, len(rows) * len(arms)**2, "recorded timings checked")


def main():
    verify(read("minimax.json"))
    for module, args, filename in (
        ("collision", [], "collision.json"),
        ("short_witness", [], "short.json"),
        ("causal", ["verify"], "causal.json"),
        ("spectrum_check", [], "spectrum.json"),
        ("rank_check", [], "rank.json"),
        ("verify_smith", [], "smith_check.json"),
    ):
        result = subprocess.check_output([sys.executable, "-BS", "-m", f"research.integer_evidence.{module}", *args])
        require(json.loads(result) == read(filename), f"receipt mismatch in {filename}")
        print(filename, "replayed")

    cfg = read("protocol.json")
    for filename in ("bench_pilot.json", "bench.json"):
        benchmark(filename, cfg["benchmark"])
    saved = read("checkpoints.json")
    rows = saved["rows"]
    task = cfg["checkpoint_diagnostic"]
    require(len(rows) == len({x["checkpoint_sha256"] for x in rows}) == task["expected"], "checkpoint grid")
    require(all(set(r["max_abs"]) == set(task["arms"]) for r in rows), "missing mode")
    require(max(max(x["max_abs"].values()) for x in rows) == saved["worst"] <= task["max_absolute"], "head error")
    print(len(rows), "saved heads,", len({x["input_sha256"] for x in rows}), "distinct inputs")


if __name__ == "__main__":
    main()
