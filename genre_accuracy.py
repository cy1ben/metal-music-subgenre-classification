"""Display song-level accuracy by true genre from a benchmark report."""

import argparse
import json
from collections import Counter
from pathlib import Path

from common import GENRES, ROOT


MODEL_NAMES = {
    "knn": "KNN",
    "kernel_svm": "RBF SVM",
    "random_forest": "Random forest",
    "cnn": "Original CNN",
    "cnn_optimized": "Optimized CNN",
    "cnn_reoptimized": "CNN v2",
    "cnn_group_cv": "CNN v3",
    "cnn_iterative": "CNN v4",
}
COHORTS = ("overall", "same_band", "unseen_band")
DEFAULT_REPORT = ROOT / "results" / "cnn_15s_12_cleaned_iterative.json"
if not DEFAULT_REPORT.is_file():
    DEFAULT_REPORT = ROOT / "results" / "four_models_15s_12_cleaned.json"
    if not DEFAULT_REPORT.is_file():
        DEFAULT_REPORT = ROOT / "results" / "four_models_15s_10_12_16_clips.json"


def summarize(report, clips, cohort, models):
    """Count correctly classified songs and support for each true genre."""
    support = Counter()
    correct = {name: Counter() for name in models}
    seen = set()
    version = f"clips_{clips}"
    for song in report["song_predictions"]:
        record_id = song["record_id"]
        genre = song["genre"]
        group = song["source_group"]
        if not record_id or record_id in seen:
            raise ValueError(f"Invalid or repeated song ID: {record_id!r}.")
        if genre not in GENRES or group not in COHORTS[1:]:
            raise ValueError(f"Unknown genre or cohort for song {record_id}.")
        seen.add(record_id)
        if cohort != "overall" and group != cohort:
            continue
        support[genre] += 1
        for name in models:
            predicted = song["predictions"][name][version]
            if predicted not in GENRES:
                raise ValueError(f"Unknown prediction for {name} and song {record_id}: {predicted!r}.")
            correct[name][genre] += predicted == genre

    total = sum(support.values())
    for name in models:
        if "group_accuracy" in report:
            expected = report["group_accuracy"][cohort][name]
        else:
            expected = report["results"][name][cohort][str(clips)]
        if expected["songs"] != total or expected["correct"] != sum(correct[name].values()):
            raise ValueError(f"Song-level counts do not match the comparison summary for {name}.")
    return support, correct


def accuracy_cell(correct, songs):
    if not songs:
        return "N/A (0/0)"
    return f"{correct / songs:.2%} ({correct}/{songs})"


def print_table(support, correct, models):
    header = ["True genre", *(MODEL_NAMES[name] for name in models)]
    rows = [[genre, *(accuracy_cell(correct[name][genre], support[genre]) for name in models)]
            for genre in GENRES]
    total = sum(support.values())
    footer = ["Overall", *(accuracy_cell(sum(correct[name].values()), total) for name in models)]
    widths = [max(map(len, column)) for column in zip(header, *rows, footer)]
    for index, row in enumerate((header, *rows, footer)):
        if index in (1, len(rows) + 1):
            print("-+-".join("-" * width for width in widths))
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="Path to a benchmark JSON report.")
    parser.add_argument("--clips", type=int, help="Clips per song; defaults to the largest setting in the report.")
    parser.add_argument("--cohort", choices=COHORTS, default="overall")
    parser.add_argument("--model", choices=MODEL_NAMES, help="Show one of the models in the report.")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        sample = report["song_predictions"][0]["predictions"]
        if "clip_counts" in report:
            versions = sorted(int(value) for value in report["clip_counts"])
        else:
            first_model = next(iter(sample.values()))
            versions = sorted(int(key.removeprefix("clips_")) for key in first_model if key.startswith("clips_"))
        if not versions:
            raise ValueError("The report contains no clip settings.")
        clips = args.clips if args.clips is not None else max(versions)
        if clips not in versions:
            raise ValueError(f"Available clip settings: {', '.join(map(str, versions))}.")
        available = tuple(name for name in MODEL_NAMES if name in sample and f"clips_{clips}" in sample[name])
        if args.model and args.model not in available:
            raise ValueError(f"Available models: {', '.join(available)}.")
        models = (args.model,) if args.model else available
        support, correct = summarize(report, clips, args.cohort, models)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(str(error))
    print(f"Song-level accuracy | 15 s x up to {clips} clips | {args.cohort}")
    print_table(support, correct, models)


if __name__ == "__main__":
    main()
