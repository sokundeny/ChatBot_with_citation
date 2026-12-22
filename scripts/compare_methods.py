"""Check whether the differences between search methods are larger than chance.

Reads one results file made by evaluate.py. For each pair of methods and each metric it prints:
  difference   average of (second method - first method) over the questions
  95% CI       paired bootstrap: the questions are resampled many times
  p            paired randomization test: how often a difference at least this large appears when
               the two methods' scores are swapped at random; below 0.05 is usually called significant
  W/L          questions where the second method ranked the right chunk higher / lower

    python scripts/compare_methods.py                 # newest file in reports/results
    python scripts/compare_methods.py --results FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np

RESULTS_FOLDER = Path(__file__).resolve().parent.parent / "reports" / "results"
PAIRS = (("tfidf", "bm25"), ("tfidf", "dense"), ("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid"))
METRICS = {
    "MRR@10": lambda rank: 1 / rank if rank else 0.0,
    "Hit@6": lambda rank: float(rank is not None and rank <= 6),
}
SAMPLES = 20_000


def compare(first: np.ndarray, second: np.ndarray, seed: int = 0) -> tuple[float, float, float, float]:
    """Difference of the means, its 95% confidence interval, and the two-sided p-value."""
    rng = np.random.default_rng(seed)
    differences = second - first
    count = len(differences)
    mean = differences.mean()
    resampled = differences[rng.integers(0, count, (SAMPLES, count))].mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    swapped = (rng.choice([-1, 1], (SAMPLES, count)) * differences).mean(axis=1)
    p = (np.sum(np.abs(swapped) >= abs(mean) - 1e-12) + 1) / (SAMPLES + 1)
    return mean, low, high, p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="Default: the newest file in reports/results")
    args = parser.parse_args()
    path = args.results or max(RESULTS_FOLDER.glob("*.json"), default=None)
    if path is None:
        parser.error("no results yet; run python scripts/evaluate.py first")
    record = json.loads(path.read_text(encoding="utf-8"))
    ranks = {method: [row["chunk_rank"] for row in rows] for method, rows in record["ranks"].items()}
    ids = {method: [row["id"] for row in rows] for method, rows in record["ranks"].items()}
    assert len({tuple(value) for value in ids.values()}) == 1, "methods were run on different questions"

    print(f"{path.name}: {record['question_count']} questions")
    print(f"{'Pair':18}{'Metric':8}{'diff':>8}{'95% CI':>20}{'p':>8}{'W/L':>9}")
    for a, b in PAIRS:
        order = [((x or 99) > (y or 99)) - ((x or 99) < (y or 99)) for x, y in zip(ranks[a], ranks[b])]
        for metric, value in METRICS.items():
            mean, low, high, p = compare(*(np.array([value(r) for r in ranks[m]]) for m in (a, b)))
            print(f"{a + ' -> ' + b:18}{metric:8}{mean:+8.3f}{f'[{low:+.3f}, {high:+.3f}]':>20}{p:8.3f}"
                  f"{f'{order.count(1)}/{order.count(-1)}':>9}")


if __name__ == "__main__":
    main()
