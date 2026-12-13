"""Select a spectral CNN recipe on training artists and compare it on the frozen test set."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import AUDIO_CONFIG, GENRES, LABEL_TO_ID, ROOT, identity, membership, read_csv, validate_test_membership
from dataset import MetalDataset
from predict import load_model
from train_cnn_optimized import (
    BATCH, LR, SEED, WEIGHT_DECAY, build_model, cache_training, grouped_validation,
    set_seed, train_epoch, validate,
)


MODELS = ("knn", "kernel_svm", "random_forest", "cnn_optimized", "cnn_reoptimized")
GROUPS = ("same_band", "unseen_band", "overall")
CHECKPOINT = "cnn_optimized_15s_12clips_cleaned_v2.pth"
REPORT = "cnn_15s_12_cleaned_reoptimization.json"


def song_accuracy(predictions, targets, group_indices):
    votes = np.zeros((len(targets), len(GENRES)), dtype=int)
    np.add.at(votes, (group_indices, predictions), 1)
    correct = votes.argmax(axis=1) == targets
    counts = np.bincount(targets, minlength=len(GENRES))
    per_genre = np.bincount(targets[correct], minlength=len(GENRES)) / counts
    return float(correct.mean()), float(per_genre.mean()), dict(zip(GENRES, per_genre.tolist()))


def fit(cache, partition, device, amp, mixup, max_epochs, replay=None):
    set_seed(SEED)
    model = build_model("spectral", device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5,
    )
    generator = torch.Generator().manual_seed(SEED)
    if replay is None:
        indices, val, groups, targets, _ = partition
    else:
        indices = torch.arange(len(cache[0]), device=cache[0].device)
    history = []
    best, best_key = None, (-1.0, -1.0)
    for epoch in range(1, max_epochs + 1):
        if replay is not None:
            optimizer.param_groups[0]["lr"] = replay[epoch - 1]["lr"]
        lr = optimizer.param_groups[0]["lr"]
        loss, accuracy = train_epoch(model, optimizer, cache, indices, generator, nn.Identity(),
                                     device, amp, mixup=mixup)
        row = {"epoch": epoch, "lr": lr, "train_loss": loss, "train_weighted_clip_accuracy": accuracy}
        if replay is None:
            val_loss, predictions, truth = validate(model, cache, val, device, amp)
            overall, macro, recalls = song_accuracy(predictions, targets, groups)
            row.update(val_loss=val_loss, val_clip_accuracy=float((predictions == truth).mean()),
                       val_song_accuracy=overall, val_macro_song_recall=macro, val_genre_recall=recalls)
            criterion = (macro, overall)
            if criterion > best_key:
                best, best_key = row, criterion
            scheduler.step(macro)
            print(f"Mixup={mixup:g} epoch {epoch}/{max_epochs}: train {accuracy:.2%}, "
                  f"val songs {overall:.2%}, macro recall {macro:.2%}, Metalcore {recalls['metalcore']:.2%}, "
                  f"LR={lr:.5g}.", flush=True)
        else:
            print(f"Full refit {epoch}/{max_epochs}: loss {loss:.4f}, weighted clip accuracy {accuracy:.2%}.",
                  flush=True)
        history.append(row)
        if best is not None and epoch - best["epoch"] >= 8:
            break
    return model, {"mixup_alpha": mixup, "best": best, "history": history}


@torch.inference_mode()
def compare_cnn(root, new_path, test, device, reference):
    names = {"cnn_optimized": root / "models/cnn_optimized_15s_12clips_cleaned.pth",
             "cnn_reoptimized": new_path}
    models = {}
    for name, path in names.items():
        model, config = load_model(path, device)
        if config != test.config:
            raise ValueError(f"{path.name} has a different preprocessing configuration.")
        models[name] = model.to(memory_format=torch.channels_last)
    loader = DataLoader(test, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    votes = {name: defaultdict(Counter) for name in models}
    right = Counter()
    offset = 0
    for features, labels in loader:
        x = features.to(device, memory_format=torch.channels_last, non_blocking=True)
        rows = test.rows[offset:offset + len(labels)]
        for name, model in models.items():
            logits = model(x)
            if not torch.isfinite(logits).all().item():
                raise ValueError(f"Non-finite scores for {name}.")
            for row, label, guess in zip(rows, labels.tolist(), logits.argmax(1).tolist()):
                votes[name][row["record_id"]][GENRES[guess]] += 1
                right[name] += guess == label
        offset += len(labels)
        if offset % 1280 == 0 or offset == len(test):
            print(f"Scored {offset}/{len(test)} test clips with both cleaned CNNs.", flush=True)
    for name, ballot in votes.items():
        if ballot.keys() != reference.keys():
            raise ValueError(f"{name} did not predict the complete test set.")
    predictions = []
    for key, song in reference.items():
        predictions_by_model = dict(song["predictions"])
        for name, ballot in votes.items():
            prediction = max(GENRES, key=ballot[key].__getitem__)
            if name == "cnn_optimized" and prediction != song["predictions"][name]["clips_12"]:
                raise ValueError(f"The old cleaned benchmark could not be reproduced for {key}.")
            predictions_by_model[name] = {"clips_12": prediction}
        predictions.append(dict(song, predictions=predictions_by_model,
                                cnn_clip_votes={name: dict(ballot[key]) for name, ballot in votes.items()}))
    return predictions, {name: right[name] / len(test) for name in models}


def results(predictions):
    groups = {}
    per_genre = {}
    for group in GROUPS:
        rows = [row for row in predictions if group == "overall" or row["source_group"] == group]
        groups[group] = {}
        per_genre[group] = {}
        for genre in (None, *GENRES):
            selected = [row for row in rows if genre is None or row["genre"] == genre]
            scores = {}
            for model in MODELS:
                correct = sum(row["predictions"][model]["clips_12"] == row["genre"] for row in selected)
                scores[model] = {"correct": correct, "songs": len(selected), "accuracy": correct / len(selected)}
            if genre is None:
                groups[group] = scores
            else:
                per_genre[group][genre] = scores
    return groups, per_genre


def run(root, max_epochs):
    checkpoint = root / "models" / CHECKPOINT
    output = root / "results" / REPORT
    if checkpoint.exists() or output.exists():
        raise FileExistsError("The experiment already has output. Move that output before rerunning.")

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    data = root / "data"
    original = json.loads((root / "results/four_models_15s_12_cleaned.json").read_text(encoding="utf-8"))
    reference = {row["record_id"]: row for row in original["song_predictions"]}
    metadata = read_csv(data / "metadata.csv")
    training = [row for row in metadata if row["split"] == "train"]
    testing = {row["record_id"]: row for row in metadata if row["split"] == "test"}
    expected = {(genre, group): n for genre in GENRES for group, n in (("same_band", 15), ("unseen_band", 35))}
    if (len(metadata) != 2500 or len({row["record_id"] for row in metadata}) != 2500
            or Counter(row["genre"] for row in training) != {genre: 200 for genre in GENRES}
            or testing.keys() != reference.keys()
            or Counter((row["genre"], row["source_group"]) for row in testing.values()) != expected):
        raise ValueError("The cleaned 2,000/500-song benchmark does not match the experiment.")
    for key, row in testing.items():
        for field in ("title", "artist", "genre", "source_group"):
            if row[field] != reference[key][field]:
                raise ValueError(f"Test song metadata differs from the benchmark: {key}.")
    fitted = membership(training)
    fit_artists = set(fitted["artists"])
    for row in testing.values():
        expected_same_band = identity(row["artist"]) in fit_artists
        if expected_same_band != (row["source_group"] == "same_band"):
            raise ValueError(f"Incorrect artist cohort: {row['record_id']}.")

    clips = data / "clips_15s_12.csv"
    with TemporaryDirectory(prefix="cnn-cleaned-v2-") as scratch:
        train_set = MetalDataset(clips, Path(scratch) / "train.csv", "train", root)
        test_set = MetalDataset(clips, Path(scratch) / "test.csv", "test", root)
    validate_test_membership(test_set.rows, fitted)
    previous = torch.load(root / "models/cnn_optimized_15s_12clips_cleaned.pth",
                          map_location="cpu", weights_only=True)
    if (train_set.config != AUDIO_CONFIG or test_set.config != train_set.config
            or previous["audio_config"] != train_set.config or previous["label_mapping"] != LABEL_TO_ID
            or previous["fitted_membership"] != fitted
            or {row["audio_path"] for row in train_set.rows} != {row["audio_path"] for row in training}
            or Counter(row["record_id"] for row in test_set.rows) != {key: row["clips"] for key, row in reference.items()}
            or {"train": len(train_set), "test": len(test_set)} != original["clip_counts"]["12"]):
        raise ValueError("The cleaned feature or label configuration differs from the original evaluation.")

    print(f"Verified 2,000 training songs and the same 500 test songs; device={device}.", flush=True)
    cache = cache_training(train_set, device, amp)
    partition = grouped_validation(training, train_set.rows, cache[0].device)
    print(json.dumps({k: v for k, v in partition[-1].items() if k != "validation_artist_names"}), flush=True)
    trials = []
    for alpha in (0.0, 0.25):
        candidate, trial = fit(cache, partition, device, amp, alpha, max_epochs)
        trials.append(trial)
        del candidate
    selected = max(trials, key=lambda item: (item["best"]["val_macro_song_recall"], item["best"]["val_song_accuracy"]))
    epochs = selected["best"]["epoch"]
    print(f"Selected mixup={selected['mixup_alpha']:g}, {epochs} epochs from training-only validation.",
          flush=True)
    model, refit = fit(cache, partition, device, amp, selected["mixup_alpha"], epochs, selected["history"])
    del cache
    diagnostics = {"internal_validation": partition[-1], "trials": trials, "selected_mixup_alpha": selected["mixup_alpha"],
                   "selection_criterion": "Macro song recall, then overall song accuracy", "refit": refit["history"]}
    temporary = checkpoint.with_suffix(".pth.tmp")
    torch.save({"model": model.cpu().state_dict(), "architecture": "spectral", "label_mapping": LABEL_TO_ID,
                "audio_config": train_set.config, "fitted_membership": fitted, "training_audio_files": len(training),
                "training_clips": len(train_set), "epochs": epochs, "diagnostics": diagnostics}, temporary)
    temporary.replace(checkpoint)
    del model
    predictions, clip_accuracy = compare_cnn(root, checkpoint, test_set, device, reference)
    group_scores, genre_scores = results(predictions)
    report = {"audio_config": train_set.config, "label_mapping": LABEL_TO_ID, "checkpoint": checkpoint.name,
              "training_songs": len(training), "training_clips": len(train_set), "test_clips": len(test_set),
              "diagnostics": diagnostics, "cnn_clip_accuracy": clip_accuracy, "old_cnn_reproduced": True,
              "group_accuracy": group_scores, "per_genre": genre_scores, "song_predictions": predictions}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(group_scores), flush=True)
    print(f"Saved {checkpoint} and {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--max-epochs", type=int, default=20)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    run(args.project_root.resolve(), args.max_epochs)


if __name__ == "__main__":
    main()
