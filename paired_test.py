"""Compare the final ensemble to four baselines with a paired band-level test."""

import argparse
import json
from collections import Counter
from pathlib import Path

from common import ROOT, identity


BASELINES = ("knn", "kernel_svm", "random_forest", "cnn_group_cv")
FINAL = "cnn_iterative"


def compare(songs, baseline):
    by_band = Counter()
    gains = losses = 0
    for song in songs:
        truth = song["genre"]
        old = song["predictions"][baseline]["clips_12"] == truth
        new = song["predictions"][FINAL]["clips_12"] == truth
        by_band[identity(song["artist"])] += int(new) - int(old)
        gains += new and not old
        losses += old and not new

    # Enumerate the exact null distribution by flipping one sign per band.
    distribution = Counter({0: 1})
    for difference in by_band.values():
        if difference == 0:
            continue
        next_distribution = Counter()
        for total, count in distribution.items():
            next_distribution[total + difference] += count
            next_distribution[total - difference] += count
        distribution = next_distribution
    observed = gains - losses
    extreme = sum(count for total, count in distribution.items() if abs(total) >= abs(observed))
    return {
        "v4_only_correct": gains,
        "comparison_only_correct": losses,
        "band_count": len(by_band),
        "paired_permutation_p": extreme / sum(distribution.values()),
    }


def analyze(songs):
    if not songs:
        raise ValueError("The benchmark contains no songs.")
    results = {name: compare(songs, name) for name in BASELINES}
    order = sorted(results, key=lambda name: results[name]["paired_permutation_p"])
    adjusted = 0.0
    for i, name in enumerate(order):
        p_value = results[name]["paired_permutation_p"]
        adjusted = max(adjusted, min(1.0, (len(order) - i) * p_value))
        results[name]["holm_adjusted_p"] = adjusted
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results/cnn_15s_12_cleaned_iterative.json")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(analyze(report["song_predictions"]), indent=2))


if __name__ == "__main__":
    main()
