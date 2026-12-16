"""Check the two aggregate replays and compare like-for-like group payloads."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def audit(name):
    cfg = json.loads((HERE / "protocol.json").read_text())
    data = json.loads((HERE / (name + ".json")).read_text())
    rows = {(r["layer"], r["n"], r["group"], r["bits"], r["denominator"]): r for r in data}
    cases = [(layer, n, g) for layer in cfg["layers"] for n in cfg["lengths"] for g in range(4)]
    if len(data) != len(rows) or len(rows) != len(cases) * 6:
        raise ValueError("missing or duplicate decisions")
    out = []
    for den in cfg["denominators"]:
        for b in (16, 8, 12):
            sample = [rows[case + (b, den)] for case in cases]
            for r in sample:
                n, k, v = r["n"], r["refined"], r["values"]
                if not 0 <= v <= k <= n or (b == 16 and k != n):
                    raise ValueError("impossible selection")
                if not 0 <= r["max_bound"] <= 1 / den or not 0 <= r["max_error"] <= r["max_bound"] + 1e-9:
                    raise ArithmeticError("bound violation")
                base = 16 * b * n + 256 * v
                metadata = n + 16 if name == "refined" else 0
                if r["logical"] != base + 16 * (16 - b) * k + metadata:
                    raise ValueError("logical payload mismatch")
                lines = r["aligned"] - base - (n + 128 if metadata else 0)
                if lines % 128 or not 16 * (16 - b) * k <= lines <= min(128 * k, 16 * (16 - b) * n):
                    raise ValueError("misaligned payload")
            total = sum(r["n"] for r in sample)
            aligned = sum(r["aligned"] for r in sample)
            out.append(
                dict(
                    study=name,
                    denominator=den,
                    bits=b,
                    dense=512 * total,
                    rows=total,
                    skipped_k=sum(r["n"] - r["refined"] for r in sample),
                    skipped_v=sum(r["n"] - r["values"] for r in sample),
                    groups_skipping_both=sum(r["refined"] < r["n"] for r in sample),
                    logical=sum(r["logical"] for r in sample),
                    aligned=aligned,
                    saved_fraction=1 - aligned / (512 * total),
                    wins_vs_full_key=sum(
                        rows[l, n, g, b, den]["aligned"] < rows[l, n, g, 16, den]["aligned"] for l, n, g in cases
                    ),
                    losses_vs_full_key=sum(
                        rows[l, n, g, b, den]["aligned"] > rows[l, n, g, 16, den]["aligned"] for l, n, g in cases
                    ),
                    max_error=max(r["max_error"] for r in sample),
                    max_bound=max(r["max_bound"] for r in sample),
                )
            )
    return out


if __name__ == "__main__":
    print(json.dumps(audit("pilot") + audit("refined"), indent=2))
