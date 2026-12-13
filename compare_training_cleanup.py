"""Compare frozen v4 CNN recipes trained before and after dataset cleaning."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cnn_optimized import SpectralEnsemble
from common import GENRES, LABEL_TO_ID, ROOT, identity, membership, read_csv, record_key
from dataset import MetalDataset, feature_config
from optimize_cnn_group_cv import pooling
from optimize_cnn_iterative import CHECKPOINT, MODEL_KEY, REPORT, Recipe, fit_epochs
from predict import load_model
from train_cnn_optimized import BATCH, cache_training


OLD_MODEL = "cnn_v4_precleanup_training.pth"
OUTPUT = "cnn_v4_training_cleanup_ab.json"


class ManifestDataset(MetalDataset):
    """Load archived feature files without resolving the relocated raw audio."""

    def __init__(self, root, rows, config):
        self.root = root
        self.rows = rows
        self.config = config
        self.label_to_id = LABEL_TO_ID


def read_manifest(root, directory):
    metadata = read_csv(directory / "metadata.csv")
    clips = read_csv(directory / "clips_15s_12.csv")
    originals = {row["audio_path"]: row for row in metadata}
    if (len(originals) != len(metadata) or len({row["clip_id"] for row in clips}) != len(clips)
            or {row["audio_path"] for row in clips} != originals.keys()):
        raise ValueError(f"Incomplete or duplicated song/clip mapping in {directory}.")
    fields = ("record_id", "artist", "title", "genre", "split", "source_group")
    for row in clips:
        if any(row[field] != originals[row["audio_path"]][field] for field in fields):
            raise ValueError(f"Clip disagrees with its original metadata: {row['clip_id']}.")
    config = feature_config(root, clips)
    training = [row for row in metadata if row["split"] == "train"]
    test = {row["record_id"]: row for row in metadata if row["split"] == "test"}
    quotas = {(genre, group): n for genre in GENRES for group, n in (("same_band", 15), ("unseen_band", 35))}
    if (Counter(row["genre"] for row in training) != {genre: 200 for genre in GENRES}
            or Counter((row["genre"], row["source_group"]) for row in test.values()) != quotas):
        raise ValueError(f"The train/test quotas changed in {directory}.")
    train_set = ManifestDataset(root, [row for row in clips if row["split"] == "train"], config)
    test_set = ManifestDataset(root, [row for row in clips if row["split"] == "test"], config)
    return training, test, train_set, test_set


def check_cohorts(training, testing):
    seen_songs = {record_key(row["artist"], row["title"]) for row in training}
    seen_bands = {identity(row["artist"]) for row in training}
    for row in testing.values():
        if record_key(row["artist"], row["title"]) in seen_songs:
            raise ValueError(f"The same song occurs in both partitions: {row['record_id']}.")
        if (identity(row["artist"]) in seen_bands) != (row["source_group"] == "same_band"):
            raise ValueError(f"The training version changes the test cohort: {row['record_id']}.")


def refit_old_training(path, recipes, training, dataset, device, amp):
    cache = cache_training(dataset, device, amp)
    indices = torch.arange(len(dataset), device=cache[0].device)
    owners = [row["audio_path"] for row in dataset.rows]
    members, history = [], {}
    for recipe in recipes:
        progress = []
        for model, row in fit_epochs(recipe, cache, indices, owners, device, amp):
            progress.append(row)
            print(f"Historical training {recipe.name}: {row['stage']} epoch {row['epoch']}, "
                  f"accuracy {row['accuracy']:.2%}.", flush=True)
        members.append(model.cpu())
        history[recipe.name] = progress
    checkpoint = {"architecture": "spectral_ensemble", "model": SpectralEnsemble(members).state_dict(),
                  "member_architectures": [recipe.architecture for recipe in recipes],
                  "audio_config": dataset.config, "label_mapping": LABEL_TO_ID, "song_aggregation": "probability",
                  "training_audio_files": len(training), "training_clips": len(dataset),
                  "fitted_membership": membership(training), "training_snapshot": "pre_cleanup",
                  "training_history": history}
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    return history


@torch.inference_mode()
def predict_both(dataset, reference, models, device):
    probabilities = {name: [] for name in models}
    order = {key: index for index, key in enumerate(reference)}
    owners = np.asarray([order[row["record_id"]] for row in dataset.rows])
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    processed = 0
    for features, _ in loader:
        features = features.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        for name, model in models.items():
            values = model(features).float().softmax(1)
            if not values.isfinite().all().item():
                raise ValueError(f"Non-finite scores from {name}.")
            probabilities[name].append(values.cpu().numpy())
        processed += len(features)
        if processed % 1600 == 0 or processed == len(dataset):
            print(f"Both v4 ensembles evaluated {processed}/{len(dataset)} clips.", flush=True)
    predicted = {name: pooling(np.concatenate(batches), owners, len(reference)).argmax(1)
                 for name, batches in probabilities.items()}
    return [{"record_id": key, "artist": row["artist"], "title": row["title"], "genre": row["genre"],
             "source_group": row["source_group"], "predictions": {name: GENRES[ids[i]] for name, ids in predicted.items()}}
            for i, (key, row) in enumerate(reference.items())]


def summarize(songs):
    output = {}
    for group in ("same_band", "unseen_band", "overall"):
        selected = [row for row in songs if group == "overall" or row["source_group"] == group]
        scores = {}
        for model in selected[0]["predictions"]:
            correct = sum(row["predictions"][model] == row["genre"] for row in selected)
            scores[model] = {"correct": correct, "songs": len(selected), "accuracy": correct / len(selected)}
        output[group] = scores
    return output


def run(root, archive_data=None):
    results = root / "results"
    target = root / "models" / OLD_MODEL
    output = results / OUTPUT
    if target.exists() or output.exists():
        raise FileExistsError("The v4 training data comparison already has output.")
    previous = json.loads((results / REPORT).read_text(encoding="utf-8"))
    if archive_data is None:
        earlier = json.loads((results / "four_models_15s_12_cleaned.json").read_text(encoding="utf-8"))
        backup = earlier.get("cleanup", {}).get("backup_path")
        if not backup:
            raise ValueError("Pass --archive-data with the archived pre-cleanup data directory.")
        archive_data = Path(backup) / "data"
    archive = archive_data.resolve()
    data = {"old": read_manifest(root, archive), "cleaned": read_manifest(root, root / "data")}
    old_training, _, old_features, _ = data["old"]
    clean_training, _, clean_features, _ = data["cleaned"]
    for training, _, _, _ in data.values():
        for _, testing, _, _ in data.values():
            check_cohorts(training, testing)
    if (len(old_features) != 23996 or len(clean_features) != 23988
            or dict(old_features.config, min_clip_rms=clean_features.config["min_clip_rms"]) != clean_features.config):
        raise ValueError("Archived and current releases use incompatible audio features.")
    recipes = [Recipe(**item) for item in previous["diagnostics"]["selected_recipes"]]
    current_checkpoint = root / "models" / CHECKPOINT
    saved = torch.load(current_checkpoint, map_location="cpu", weights_only=True)
    if (saved["fitted_membership"] != membership(clean_training) or saved["training_clips"] != len(clean_features)
            or saved["audio_config"] != clean_features.config
            or saved["diagnostics"]["selected_recipes"] != previous["diagnostics"]["selected_recipes"]):
        raise ValueError("The cleaned v4 checkpoint differs from its recorded training configuration.")
    del saved
    reference = {row["record_id"]: row for row in previous["song_predictions"]}
    if {row["record_id"] for row in data["cleaned"][3].rows} != reference.keys():
        raise ValueError("The cleaned test song IDs differ from the v4 evaluation.")
    for key, row in data["cleaned"][1].items():
        if any(row[field] != reference[key][field] for field in ("artist", "title", "genre", "source_group")):
            raise ValueError("A cleaned test song differs from the v4 evaluation.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Using {device}. Refit frozen v4 recipes on {len(old_training)} historical files.", flush=True)
    history = refit_old_training(target, recipes, old_training, old_features, device, amp)
    models = {}
    for name, path in (("old_train", target), ("cleaned_train", current_checkpoint)):
        model, config = load_model(path, device)
        if dict(config, min_clip_rms=clean_features.config["min_clip_rms"]) != clean_features.config:
            raise ValueError(f"Unexpected feature config for {path.name}.")
        models[name] = model.to(memory_format=torch.channels_last)
    prediction = {}
    for name, (_, testing, _, dataset) in data.items():
        print(f"Scoring both checkpoints on the {name} test release.", flush=True)
        prediction[name] = predict_both(dataset, testing, models, device)
    for row in prediction["cleaned"]:
        if row["predictions"]["cleaned_train"] != reference[row["record_id"]]["predictions"][MODEL_KEY]["clips_12"]:
            raise ValueError(f"Cleaned v4 test prediction did not reproduce: {row['record_id']}.")
    common = {row["record_id"] for row in prediction["old"]} & reference.keys()
    if len(common) != 457:
        raise ValueError("The historical and cleaned test releases do not share the expected 457 songs.")
    scores = {name: summarize(rows) for name, rows in prediction.items()}
    retained = summarize([row for row in prediction["cleaned"] if row["record_id"] in common])
    report = {"training_recipes": previous["diagnostics"]["selected_recipes"], "historical_training_history": history,
              "test_release_results": scores, "retained_test_songs_with_cleaned_features": retained,
              "historic_train_files": len(old_training), "historic_train_unique_ids": len(membership(old_training)["records"]),
              "cleaned_train_files": len(clean_training), "test_predictions": prediction,
              "cleaned_v4_predictions_reproduced": True}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(scores), flush=True)
    print(f"Saved {output} and {target}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--archive-data", type=Path, help="Archived data directory containing the pre-cleanup manifests.")
    args = parser.parse_args()
    run(args.project_root.resolve(), args.archive_data)


if __name__ == "__main__":
    main()
