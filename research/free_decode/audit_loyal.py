"""Check the downloaded benchmark receipt without access to the temporary VM."""

from pathlib import Path
import json
import hashlib
import re

from research.free_decode.loyal_cuda import CPP, PATCH, REV, WEIGHTS, digest

ROOT = Path(__file__).parent
RESULT = "e5c1a3a098ee84e4335f4608dd2cf206a2bef30528c8142a1bfd08b59f14da2e"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def report():
    probe = json.loads((ROOT / "gpu_pass.txt").read_text().removeprefix("GPU_PASS "))
    path = ROOT / "loyal.json"
    check(digest(path) == RESULT, "changed export")
    result = json.loads(path.read_text())
    check(all(result[k] == probe[k] for k in ("gpu", "torch", "vram")), "device")
    check(probe["histograms"] == 3 and probe["groups"] == 3125 and probe["excess"] == probe["worse"] == 0, "probe")
    check(all(0 <= probe[str(n)] <= 1e-5 for n in (4096, 8192, 16384)), "attention")
    check(
        (result["revision"], result["weights"], result["cpp"], result["patch"]) == (REV, WEIGHTS, CPP, PATCH),
        "input pins",
    )
    check([r["repeats"] for r in result["tests"]] == [0, 64, 256], "cases")
    check(0 < result["setup_s"] < result["elapsed_s"] < 1260, "elapsed")
    data = []
    for r in result["tests"]:
        check(r["offload"] == ["66", "66"] and r["match"] is True, "offload and answer")
        check(r["output_sha256"] == hashlib.sha256(b"ORCHID").hexdigest(), "answer digest")
        row = {}
        for name, line, unit in zip(("prefill", "decode"), r["metrics"][2:], ("tokens", "runs"), strict=True):
            match = re.search(r"time =\s*([\d.]+) ms /\s*(\d+) " + unit + r".*?([\d.]+) tokens per second", line)
            ms, num, rate = match.groups()
            check(abs(int(num) * 1000 / float(ms) - float(rate)) < 0.02, "counter mismatch")
            row[name] = dict(count=int(num), ms=float(ms), tokens_per_s=float(rate))
        data.append(row)
    return data


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
