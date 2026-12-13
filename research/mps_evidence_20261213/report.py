import hashlib
import json
import statistics
import sys
from pathlib import Path


def main():
    source = Path(sys.argv[1]).read_bytes()
    data = json.loads(source)
    if data["stage"] != "complete" or data["backend"] != "mps":
        raise ValueError("incomplete or wrong device")
    for path, digest in data["sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    for row in data["rows"]:
        for arm, samples in row["samples_ms"].items():
            if len(samples) != 6 or statistics.median(samples) != row["median_ms"][arm]:
                raise ValueError((arm, row["n"]))
    for key in ("processes_before_timing", "processes_after_timing"):
        data[key] = [{"cpu_pct": row["cpu_pct"]} for row in data[key]]
    data["private_raw_sha256"] = hashlib.sha256(source).hexdigest()
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
