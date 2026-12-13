"""Select a CNN and song pooling rule on five artist-disjoint training folds."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader

from augmentation import SpecAugment
from cnn_optimized import SpectralCNN, SpectralEnsemble
from common import AUDIO_CONFIG, GENRES, LABEL_TO_ID, ROOT, identity, membership, read_csv, validate_test_membership
from dataset import MetalDataset
from predict import load_model
from train_cnn_optimized import BATCH, LR, WEIGHT_DECAY, batch_data, cache_training, set_seed, train_epoch


CHECKPOINT = "cnn_optimized_15s_12clips_cleaned_v3.pth"
REPORT = "cnn_15s_12_cleaned_group_cv.json"
MODEL_KEY = "cnn_group_cv"


@dataclass(frozen=True)
class Recipe:
    name: str
    seed: int
    group_norm: bool = False
    specaugment: bool = False


RECIPES = (Recipe("batch_norm", 42), Recipe("mild_specaugment", 73, specaugment=True),
           Recipe("group_norm", 113, group_norm=True))


def make_folds(songs, clips, storage):
    order = {row["record_id"]: index for index, row in enumerate(songs)}
    targets = np.asarray([LABEL_TO_ID[row["genre"]] for row in songs])
    artists = np.asarray([identity(row["artist"]) for row in songs])
    owners = np.asarray([order[row["record_id"]] for row in clips])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    seen = set()
    for fit_songs, val_songs in splitter.split(songs, targets, artists):
        if (set(artists[fit_songs]) & set(artists[val_songs]) or seen & set(val_songs)
                or len(np.unique(targets[val_songs])) != len(GENRES)):
            raise ValueError("Invalid training-only fold membership.")
        seen.update(val_songs)
        fit = np.flatnonzero(np.isin(owners, fit_songs))
        val = np.flatnonzero(np.isin(owners, val_songs))
        summary = {"fit_songs": len(fit_songs), "val_songs": len(val_songs),
                   "fit_bands": len(set(artists[fit_songs])), "val_bands": len(set(artists[val_songs]))}
        folds.append((torch.from_numpy(fit).to(storage), torch.from_numpy(val).to(storage),
                      np.searchsorted(val_songs, owners[val]), val_songs, summary))
    if len(seen) != len(songs):
        raise ValueError("Every training song must receive one out-of-fold prediction.")
    return folds, targets


def pooling(scores, owners, song_count, vote_ids=None):
    summed = np.zeros((song_count, len(GENRES)), dtype=np.float64)
    clips = np.bincount(owners, minlength=song_count)
    if not np.all(clips):
        raise ValueError("At least one song has no clips.")
    if vote_ids is None:
        np.add.at(summed, owners, scores)
    else:
        np.add.at(summed, (owners, vote_ids), 1)
    return summed / clips[:, None]


def metrics(scores, targets):
    right = scores.argmax(1) == targets
    counts = np.bincount(targets, minlength=len(GENRES))
    recall = np.bincount(targets[right], minlength=len(GENRES)) / counts
    return {"accuracy": float(right.mean()), "macro_recall": float(recall.mean()),
            "per_genre_recall": dict(zip(GENRES, recall.tolist()))}


@torch.inference_mode()
def validate(model, cache, indices, owners, song_count, device, amp):
    model.eval()
    probabilities = []
    for batch in indices.split(BATCH):
        x, _ = batch_data(cache, batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        probabilities.append(logits.float().softmax(1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite validation scores.")
    return (pooling(probabilities, owners, song_count),
            pooling(None, owners, song_count, probabilities.argmax(1)))


def train(recipe, epochs, cache, indices, device, amp, validation=None):
    set_seed(recipe.seed)
    model = SpectralCNN(len(GENRES), group_norm=recipe.group_norm).to(
        device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(recipe.seed)
    augment = SpecAugment(frequency_mask=8, time_mask=24, probability=0.4) if recipe.specaugment else nn.Identity()
    history = []
    for epoch in range(1, epochs + 1):
        lr = LR * 0.5 ** (int(epoch >= 6) + int(epoch >= 9))
        optimizer.param_groups[0]["lr"] = lr
        loss, accuracy = train_epoch(model, optimizer, cache, indices, generator, augment, device, amp)
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss, "train_clip_accuracy": accuracy})
        if validation is not None:
            validation(model, epoch)
        else:
            print(f"Refit {recipe.name} {epoch}/{epochs}: training clips {accuracy:.2%}.", flush=True)
    return model, history


def cross_validate(cache, folds, targets, device, amp, epochs):
    trials = {}
    for recipe in RECIPES:
        # Axis 1 uses the global training-song order across all five folds.
        shape = (epochs, len(targets), len(GENRES))
        probabilities, votes = np.zeros(shape), np.zeros(shape)
        for fold_id, (fit, val, owners, members, _) in enumerate(folds, start=1):
            def record(model, epoch):
                p, v = validate(model, cache, val, owners, len(members), device, amp)
                probabilities[epoch - 1, members] = p
                votes[epoch - 1, members] = v
                accuracy = metrics(p, targets[members])["macro_recall"]
                print(f"Fold {fold_id}/5 {recipe.name}, epoch {epoch}/{epochs}, "
                      f"macro song recall {accuracy:.2%}.", flush=True)

            model, _ = train(recipe, epochs, cache, fit, device, amp, validation=record)
            del model
        trials[recipe.name] = {"probability": probabilities, "vote": votes}
    return trials


def select(trials, targets, epochs):
    candidates = []
    member_epochs = {}
    for recipe in RECIPES:
        best_probability = -1.0
        for epoch in range(1, epochs + 1):
            for method, history in trials[recipe.name].items():
                score = metrics(history[epoch - 1], targets)
                candidates.append({"members": [recipe.name], "epochs": [epoch], "method": method, **score})
                if method == "probability" and score["macro_recall"] > best_probability:
                    best_probability = score["macro_recall"]
                    member_epochs[recipe.name] = epoch

    for size in range(2, len(RECIPES) + 1):
        for members in combinations(member_epochs, size):
            lengths = [member_epochs[name] for name in members]
            components = [trials[name]["probability"][epoch - 1] for name, epoch in zip(members, lengths)]
            score = metrics(np.mean(components, axis=0), targets)
            candidates.append({"members": list(members), "epochs": lengths, "method": "probability", **score})

    candidates.sort(key=lambda item: (item["macro_recall"], item["accuracy"], -len(item["members"]),
                                      -sum(item["epochs"])), reverse=True)
    return candidates[0], candidates


def refit(cache, selected, device, amp):
    histories, members, norms = {}, [], []
    recipes = {recipe.name: recipe for recipe in RECIPES}
    all_clips = torch.arange(len(cache[0]), device=cache[0].device)
    for name, epochs in zip(selected["members"], selected["epochs"]):
        recipe = recipes[name]
        model, history = train(recipe, epochs, cache, all_clips, device, amp)
        histories[name] = history
        members.append(model.cpu())
        norms.append(recipe.group_norm)
    if len(members) == 1:
        architecture = "spectral_group" if norms[0] else "spectral"
        model = members[0]
    else:
        architecture = "spectral_ensemble"
        model = SpectralEnsemble(members)
    return model, architecture, norms, histories


@torch.inference_mode()
def test_scores(checkpoint, test_set, reference, device, model_key=MODEL_KEY):
    model, config = load_model(checkpoint, device)
    if test_set.config != config:
        raise ValueError("Test features use a different audio configuration.")
    model.to(memory_format=torch.channels_last)
    loader = DataLoader(test_set, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    batches = []
    for features, _ in loader:
        inputs = features.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        batches.append(model(inputs).float().softmax(1).cpu().numpy())
    probabilities = np.concatenate(batches)
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite test scores.")
    order = {key: index for index, key in enumerate(reference)}
    owners = np.asarray([order[row["record_id"]] for row in test_set.rows])
    guesses = probabilities.argmax(1) if model.song_aggregation == "vote" else None
    songs = pooling(probabilities, owners, len(reference), guesses)
    output = []
    for row, prediction in zip(reference.values(), songs.argmax(1)):
        predictions = dict(row["predictions"], **{model_key: {"clips_12": GENRES[prediction]}})
        output.append(dict(row, predictions=predictions))
    targets = np.asarray([LABEL_TO_ID[row["genre"]] for row in test_set.rows])
    return output, float((probabilities.argmax(1) == targets).mean())


def summarize(songs):
    by_group, per_genre = {}, {}
    models = songs[0]["predictions"]
    for group in ("same_band", "unseen_band", "overall"):
        rows = [row for row in songs if group == "overall" or row["source_group"] == group]
        per_genre[group] = {}
        for genre in (None, *GENRES):
            selected = [row for row in rows if genre is None or row["genre"] == genre]
            metrics_by_model = {}
            for model in models:
                correct = sum(row["predictions"][model]["clips_12"] == row["genre"] for row in selected)
                metrics_by_model[model] = {"correct": correct, "songs": len(selected),
                                          "accuracy": correct / len(selected)}
            if genre is None:
                by_group[group] = metrics_by_model
            else:
                per_genre[group][genre] = metrics_by_model
    return by_group, per_genre


def run(root, epochs):
    checkpoint = root / "models" / CHECKPOINT
    output = root / "results" / REPORT
    if checkpoint.exists() or output.exists():
        raise FileExistsError(f"Cannot overwrite existing CNN results: {checkpoint.name} or {output.name}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    data = root / "data"
    metadata = read_csv(data / "metadata.csv")
    training = [row for row in metadata if row["split"] == "train"]
    if Counter(row["genre"] for row in training) != {genre: 200 for genre in GENRES}:
        raise ValueError("Expected 2,000 cleaned training songs evenly distributed across ten genres.")
    with TemporaryDirectory(prefix="cnn-group-cv-train-") as scratch:
        clips = data / "clips_15s_12.csv"
        train_set = MetalDataset(clips, Path(scratch) / "train.csv", "train", root)
    fitted = membership(training)
    if (len(fitted["records"]) != 2000 or membership(train_set.rows) != fitted
            or train_set.config != AUDIO_CONFIG or len(train_set) != 23988):
        raise ValueError("Training features do not match the cleaned 12-clip dataset.")

    print(f"Caching {len(train_set)} training clips on {device}.", flush=True)
    cache = cache_training(train_set, device, amp)
    folds, targets = make_folds(training, train_set.rows, cache[0].device)
    validation = cross_validate(cache, folds, targets, device, amp, epochs)
    selected, candidates = select(validation, targets, epochs)
    del validation
    print(f"Selected from training only: {json.dumps(selected)}", flush=True)
    model, architecture, norms, histories = refit(cache, selected, device, amp)
    del cache
    diagnostics = {"folds": [fold[-1] for fold in folds], "recipes": [asdict(recipe) for recipe in RECIPES],
                   "selection": selected, "candidates": candidates, "refit_history": histories}
    temporary = checkpoint.with_suffix(".pth.tmp")
    torch.save({"model": model.state_dict(), "architecture": architecture, "group_norm": norms,
                "song_aggregation": selected["method"], "label_mapping": LABEL_TO_ID, "audio_config": train_set.config,
                "fitted_membership": fitted, "training_audio_files": len(training), "training_clips": len(train_set),
                "diagnostics": diagnostics}, temporary)
    temporary.replace(checkpoint)
    del model

    baseline = json.loads((root / "results/cnn_15s_12_cleaned_reoptimization.json").read_text(encoding="utf-8"))
    reference = {row["record_id"]: row for row in baseline["song_predictions"]}
    testing = {row["record_id"]: row for row in metadata if row["split"] == "test"}
    quota = {(genre, group): count for genre in GENRES for group, count in (("same_band", 15), ("unseen_band", 35))}
    if (reference.keys() != testing.keys()
            or Counter((r["genre"], r["source_group"]) for r in testing.values()) != quota):
        raise ValueError("Test recordings differ from the cleaned 500-song benchmark.")
    fit_artists = set(fitted["artists"])
    for key, row in testing.items():
        if (any(row[field] != reference[key][field] for field in ("artist", "title", "genre", "source_group"))
                or (identity(row["artist"]) in fit_artists) != (row["source_group"] == "same_band")):
            raise ValueError(f"Test recording differs from the benchmark: {key}.")
    with TemporaryDirectory(prefix="cnn-group-cv-test-") as scratch:
        test_set = MetalDataset(clips, Path(scratch) / "test.csv", "test", root)
    validate_test_membership(test_set.rows, fitted)
    if Counter(row["record_id"] for row in test_set.rows) != {key: row["clips"] for key, row in reference.items()}:
        raise ValueError("Test clip counts differ from the benchmark.")
    print(f"Evaluating {len(test_set)} clips from the same {len(reference)} test songs.", flush=True)
    predicted, clip_accuracy = test_scores(checkpoint, test_set, reference, device)
    group_accuracy, per_genre = summarize(predicted)
    for group, previous in baseline["group_accuracy"].items():
        if any(group_accuracy[group][model] != score for model, score in previous.items()):
            raise ValueError(f"Historical score does not match its song predictions for {group}.")
    report = {"audio_config": train_set.config, "label_mapping": LABEL_TO_ID, "checkpoint": checkpoint.name,
              "training_songs": len(training), "training_clips": len(train_set), "test_clips": len(test_set),
              "diagnostics": diagnostics, "clip_accuracy": clip_accuracy, "group_accuracy": group_accuracy,
              "per_genre": per_genre, "song_predictions": predicted}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({group: scores[MODEL_KEY] for group, scores in group_accuracy.items()}), flush=True)
    print(f"Saved {checkpoint} and {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.project_root.resolve(), args.epochs)


if __name__ == "__main__":
    main()
