import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tests.test_e10_copy_counter import _finite_risks, _worlds


def counts(period, copies, vocab, limit):
    possible = [len(_worlds(period, copies, vocab, n)) for n in range(1, limit + 1)]
    return {
        "period": period,
        "copies": copies,
        "vocabulary": vocab,
        "possible": possible,
        "impossible": [(vocab + 1) ** n - count for n, count in enumerate(possible, 1)],
    }


if __name__ == "__main__":
    cases = ((2, 2, 2, 6), (2, 3, 2, 7), (1, 2, 3, 4), (2, 1, 2, 4))
    print(
        json.dumps(
            {
                "noise": 0.5,
                "prefix_counts_by_length": [counts(*case) for case in cases],
                "final_motif_nll_nats": {
                    "period": 2,
                    "copies": 3,
                    "vocabulary": 2,
                    "length": 6,
                    "risks": _finite_risks(),
                },
            },
            indent=2,
        )
    )
