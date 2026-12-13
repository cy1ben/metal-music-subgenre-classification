"""Compare the optimized CNN with the original CNN and traditional models."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import GENRES, LABEL_TO_ID, ROOT, backup, membership, read_csv, validate_test_membership
from dataset import MetalDataset
from predict import load_model


def evaluate(root, output):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    report = json.loads((root / "results/cnn_and_traditional_comparison.json").read_text(encoding="utf-8"))
    reference = {r["record_id"]: r for r in report["song_predictions"]}
    data = root / "data"
    metadata = read_csv(data / "metadata.csv")
    training = [r for r in metadata if r["split"] == "train"]
    testing = {r["record_id"]: r for r in metadata if r["split"] == "test"}
    cohorts = Counter(r["source_group"] for r in testing.values())
    if len(training) != 2000 or testing.keys() != reference.keys() or cohorts != {"same_band": 150, "unseen_band": 350}:
        raise ValueError("The current train/test partition differs from the comparison benchmark.")
    for key, song in testing.items():
        if any(song[field] != reference[key][field] for field in ("artist", "title", "genre", "source_group")):
            raise ValueError(f"Benchmark song metadata differs: {key}.")
    with TemporaryDirectory(prefix="cnn-compare-") as scratch:
        dataset = MetalDataset(data / "clips.csv", Path(scratch) / "splits.csv", "test", root)
    if Counter(r["record_id"] for r in dataset.rows) != {key: r["clips"] for key, r in reference.items()}:
        raise ValueError("The test song clip counts differ from the benchmark.")

    models = {}
    fitted = membership(training)
    for name, filename in (("cnn", "cnn_full_train.pth"), ("cnn_optimized", "cnn_optimized.pth")):
        path = root / "models" / filename
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["fitted_membership"] != fitted or checkpoint["training_audio_files"] != 2000:
            raise ValueError(f"{name} does not use all original training files.")
        validate_test_membership(dataset.rows, checkpoint["fitted_membership"])
        model, config = load_model(path, device)
        if config != dataset.config:
            raise ValueError(f"{name} audio parameters differ from the test features.")
        models[name] = model.to(memory_format=torch.channels_last)
    diagnostics = checkpoint["diagnostics"]
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    votes = {name: defaultdict(lambda: np.zeros(len(GENRES), dtype=int)) for name in models}
    clip_correct = Counter()
    count = 0
    with torch.inference_mode():
        for x, labels in loader:
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.tolist()
            rows = dataset.rows[count:count + len(labels)]
            for row, label in zip(rows, labels):
                key = row["record_id"]
                if label != LABEL_TO_ID[testing[key]["genre"]] or row["audio_path"] != testing[key]["audio_path"]:
                    raise ValueError(f"Incorrect test clip mapping for {key}.")
            for name, model in models.items():
                logits = model(x)
                if not logits.isfinite().all().item():
                    raise ValueError(f"{name} produced non-finite logits.")
                for row, label, prediction in zip(rows, labels, logits.argmax(1).cpu().tolist()):
                    votes[name][row["record_id"]][prediction] += 1
                    clip_correct[name] += prediction == label
            count += len(rows)
            if count % 1280 == 0 or count == len(dataset):
                print(f"Evaluated {count}/{len(dataset)} test clips with both CNNs.", flush=True)

    old_changed = 0
    for key, choices in votes["cnn"].items():
        old_changed += GENRES[int(choices.argmax())] != reference[key]["predicted_genres"]["cnn"]
    if old_changed or clip_correct["cnn"] / count != report["cnn_clip_accuracy"]:
        raise ValueError(f"The original CNN could not reproduce the benchmark: {old_changed} changed song predictions.")
    right = Counter()
    correct_by_genre = Counter()
    tie_count = 0
    for key, choices in votes["cnn_optimized"].items():
        song = reference[key]
        guess = GENRES[int(choices.argmax())]
        song["predicted_genres"]["cnn_optimized"] = guess
        right[song["source_group"]] += guess == song["genre"]
        correct_by_genre[song["genre"]] += guess == song["genre"]
        tie_count += int(np.count_nonzero(choices == choices.max()) > 1)
    right["overall"] = sum(right.values())
    cohorts["overall"] = len(testing)
    results = {key: {"correct": right[key], "songs": total, "accuracy": right[key] / total}
               for key, total in cohorts.items()}
    results["vote_ties"] = tie_count
    report["results"]["cnn_optimized"] = results
    report["optimized_cnn"] = {"architecture": checkpoint["architecture"], "epochs": checkpoint["epochs"],
                               "clip_accuracy": clip_correct["cnn_optimized"] / count,
                               "correct_by_genre": dict(correct_by_genre),
                               "original_cnn_reproduced": True, "diagnostics": diagnostics}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    backup(output)
    temporary.replace(output)
    print(json.dumps({"cnn_optimized": results, "clip_accuracy": clip_correct["cnn_optimized"] / count}), flush=True)
    print(f"Report: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    evaluate(root, args.output or root / "results/cnn_optimization_comparison.json")


if __name__ == "__main__":
    main()
