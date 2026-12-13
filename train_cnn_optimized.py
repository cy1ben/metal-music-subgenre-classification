"""Diagnose and select a CNN on training artists, then refit on all training clips."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from augmentation import SpecAugment
from cnn import MetalCNN
from cnn_optimized import SpectralCNN
from common import GENRES, LABEL_TO_ID, ROOT, backup, identity, membership, read_csv, validate_mapping
from dataset import MetalDataset, assign_splits
from train import set_seed


SEED = 42
BATCH = 32
LR = 0.001
WEIGHT_DECAY = 0.0001


def build_model(architecture, device, dropout=None):
    if architecture == "spectral":
        model = SpectralCNN(len(GENRES), 0.25 if dropout is None else dropout)
    else:
        model = MetalCNN(len(GENRES))
        if dropout is not None:
            model.classifier[2].p = dropout
    return model.to(device=device, memory_format=torch.channels_last)


def cache_training(dataset, device, amp):
    dtype = torch.bfloat16 if amp else torch.float32
    sample, _ = dataset[0]
    size = len(dataset) * sample.numel() * torch.empty((), dtype=dtype).element_size()
    on_gpu = device.type == "cuda" and torch.cuda.mem_get_info(device)[0] > size + 6 * 1024**3
    storage = device if on_gpu else torch.device("cpu")
    x = torch.empty((len(dataset), *sample.shape), dtype=dtype, device=storage)
    y = torch.empty(len(dataset), dtype=torch.long, device=storage)
    for start in range(0, len(dataset), 256):
        end = min(start + 256, len(dataset))
        features, labels = zip(*(dataset[index] for index in range(start, end)))
        x[start:end].copy_(torch.stack(features))
        y[start:end] = torch.tensor(labels)
        if end == len(dataset) or end % 4096 == 0:
            print(f"Cached {end}/{len(dataset)} training clips on {storage}.", flush=True)
    return x, y


def grouped_validation(training, clips, storage):
    split_rows = assign_splits([dict(r, split="") for r in training], seed=SEED, val_ratio=0.2)
    partitions = {row["audio_path"]: row for row in split_rows}
    counts = Counter((r["split"], r["genre"]) for r in split_rows)
    if any(not counts[(split, genre)] for split in ("train", "val") for genre in GENRES):
        raise ValueError("All ten genres are required in both training-only partitions.")
    fit_artists = {identity(r["artist"]) for r in split_rows if r["split"] == "train"}
    val_artists = {identity(r["artist"]) for r in split_rows if r["split"] == "val"}
    if fit_artists & val_artists:
        raise ValueError("Artist leakage in internal validation.")
    fit, val = [], []
    val_groups, val_targets = {}, []
    group_indices = []
    for i, row in enumerate(clips):
        song = partitions[row["audio_path"]]
        if song["split"] == "train":
            fit.append(i)
        else:
            val.append(i)
            key = song["audio_path"]
            if key not in val_groups:
                val_groups[key] = len(val_targets)
                val_targets.append(LABEL_TO_ID[song["genre"]])
            group_indices.append(val_groups[key])
    summary = {"fit_audio_files": sum(part["split"] == "train" for part in split_rows),
               "validation_audio_files": len(val_targets), "fit_artists": len(fit_artists),
               "validation_artists": len(val_artists), "fit_clips": len(fit), "validation_clips": len(val),
               "validation_artist_names": sorted({r["artist"] for r in split_rows if r["split"] == "val"})}
    return (torch.tensor(fit, device=storage), torch.tensor(val, device=storage),
            np.asarray(group_indices), np.asarray(val_targets), summary)


def batch_data(cache, indices, device):
    features, labels = cache
    x = features.index_select(0, indices).to(device=device, memory_format=torch.channels_last)
    y = labels.index_select(0, indices).to(device)
    return x, y


def train_epoch(model, optimizer, cache, indices, generator, augment, device, amp, *, mixup=0.0):
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    order = torch.randperm(len(indices), generator=generator).to(indices.device)
    for batch in indices.index_select(0, order).split(BATCH):
        x, y = batch_data(cache, batch, device)
        x = augment(x)
        if mixup:
            # Use one pairing and one coefficient for the input and both target terms.
            weight = float(np.random.beta(mixup, mixup))
            partners = torch.randperm(len(y), generator=generator).to(device)
            x = x.lerp(x[partners], 1 - weight)
            paired_labels = y[partners]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if mixup:
                loss = loss.lerp(nn.functional.cross_entropy(logits, paired_labels), 1 - weight)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(y)
        predicted = logits.detach().argmax(1)
        match = (predicted == y).sum()
        if mixup:
            match = weight * match + (1 - weight) * (predicted == paired_labels).sum()
        correct += match
    if not loss_sum.isfinite().item():
        raise ValueError("Non-finite CNN training loss.")
    return loss_sum.item() / len(indices), correct.item() / len(indices)


@torch.inference_mode()
def validate(model, cache, indices, device, amp):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    labels, predicted = [], []
    for batch in indices.split(BATCH):
        x, y = batch_data(cache, batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum")
        labels.extend(y.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    if not loss_sum.isfinite().item():
        raise ValueError("Non-finite CNN validation loss.")
    return loss_sum.item() / len(indices), np.asarray(predicted), np.asarray(labels)


def small_sample_check(clip_rows, fit, cache, device, amp):
    rng = np.random.default_rng(SEED)
    indices = fit.cpu().numpy()
    chosen = []
    for label, genre in enumerate(GENRES):
        paths = set()
        quota = 13 if label < 8 else 12
        for index in rng.permutation(indices):
            row = clip_rows[index]
            if row["genre"] == genre and row["audio_path"] not in paths:
                paths.add(row["audio_path"])
                chosen.append(int(index))
                if len(paths) == quota:
                    break
    if len(chosen) != 128:
        raise ValueError("Unable to select 128 distinct training audio files for the memorization check.")
    small = torch.tensor(chosen, device=fit.device)
    set_seed(SEED)
    model = build_model("legacy", device, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    for epoch in range(1, 81):
        train_epoch(model, optimizer, cache, small, generator, nn.Identity(), device, amp)
        loss, prediction, target = validate(model, cache, small, device, amp)
        accuracy = float((prediction == target).mean())
        history.append({"epoch": epoch, "accuracy": accuracy, "loss": loss})
        if epoch % 10 == 0 or accuracy >= 0.98:
            print(f"Memorization check: {round(128 * accuracy)}/128 at epoch {epoch}.", flush=True)
        if accuracy >= 0.98:
            break
    return {"clips": len(chosen), "best_accuracy": max(r["accuracy"] for r in history), "history": history}


def run_trial(name, architecture, use_augment, epochs, patience, cache, partition, device, amp):
    fit, val, group_indices, song_targets, _ = partition
    set_seed(SEED)
    model = build_model(architecture, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4, min_lr=1e-5)
                 if patience else None)
    augment = SpecAugment().to(device).train() if use_augment else nn.Identity()
    generator = torch.Generator().manual_seed(SEED)
    history = []
    best, best_index, stale = (-1.0, float("-inf")), None, 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        loss, accuracy = train_epoch(model, optimizer, cache, fit, generator, augment, device, amp)
        val_loss, prediction, truth = validate(model, cache, val, device, amp)
        votes = np.zeros((len(song_targets), len(GENRES)), dtype=int)
        np.add.at(votes, (group_indices, prediction), 1)
        val_accuracy = float((votes.argmax(axis=1) == song_targets).mean())
        row = {"epoch": epoch, "lr": lr, "train_loss": loss, "train_clip_accuracy": accuracy,
               "val_loss": val_loss, "val_clip_accuracy": float((prediction == truth).mean()),
               "val_audio_accuracy": val_accuracy, "seconds": time.perf_counter() - start}
        history.append(row)
        print(f"{name}: epoch {epoch}/{epochs}, train {accuracy:.2%}, validation clips "
              f"{row['val_clip_accuracy']:.2%}, validation songs {val_accuracy:.2%}, lr={lr:.5g}", flush=True)
        criterion = (val_accuracy, -val_loss)
        stale = 0 if val_accuracy > best[0] else stale + 1
        if criterion > best:
            best, best_index = criterion, epoch - 1
        if scheduler:
            scheduler.step(val_loss)
        if patience and stale >= patience:
            print(f"{name}: early stopping after {epoch} epochs.", flush=True)
            break
    return {"name": name, "architecture": architecture, "specaugment": use_augment,
            "best": history[best_index], "history": history}


def fit_all(cache, selected, device, amp):
    set_seed(SEED)
    model = build_model(selected["architecture"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEED)
    augment = SpecAugment().to(device).train() if selected["specaugment"] else nn.Identity()
    indices = torch.arange(len(cache[0]), device=cache[0].device)
    history = []
    epochs = selected["best"]["epoch"]
    for item in selected["history"][:epochs]:
        start = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = item["lr"]
        loss, accuracy = train_epoch(model, optimizer, cache, indices, generator, augment, device, amp)
        row = {"epoch": item["epoch"], "lr": item["lr"], "train_loss": loss,
               "train_clip_accuracy": accuracy, "seconds": time.perf_counter() - start}
        history.append(row)
        print(f"Full refit: epoch {row['epoch']}/{epochs}, loss={loss:.4f}, accuracy={accuracy:.2%}", flush=True)
    return model, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-epochs", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.pilot_epochs <= args.max_epochs:
        raise ValueError("Expected a positive pilot budget no greater than the epoch limit.")
    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    data = root / "data"
    training = [r for r in read_csv(data / "metadata.csv") if r["split"] == "train"]
    baseline = torch.load(root / "models/cnn_full_train.pth", map_location="cpu", weights_only=True)
    validate_mapping(baseline["label_mapping"])
    with TemporaryDirectory(prefix="cnn-optimize-") as scratch:
        dataset = MetalDataset(data / "clips.csv", Path(scratch) / "splits.csv", "train", root)
    if not training or any(r["split"] != "train" for r in dataset.rows):
        raise ValueError("Expected a non-empty training-only dataset.")
    if {r["audio_path"] for r in dataset.rows} != {r["audio_path"] for r in training}:
        raise ValueError("Processed data does not cover every training file.")
    feature_keys = ("sample_rate", "clip_seconds", "n_fft", "hop_length", "n_mels", "n_mfcc")
    if (any(dataset.config[key] != baseline["audio_config"][key] for key in feature_keys)
            or dataset.label_to_id != baseline["label_mapping"]):
        raise ValueError("The original CNN used a different feature or label configuration.")
    print(f"Verified the feature parameters and all {len(training)} training files. Device: {device}.", flush=True)
    cache = cache_training(dataset, device, amp)
    partition = grouped_validation(training, dataset.rows, cache[0].device)
    print(json.dumps({k: v for k, v in partition[-1].items() if k != "validation_artist_names"}), flush=True)
    tiny = small_sample_check(dataset.rows, partition[0], cache, device, amp)
    trials = [run_trial("legacy_augmented", "legacy", True, args.pilot_epochs, None, cache, partition, device, amp),
              run_trial("legacy_no_augmentation", "legacy", False, args.pilot_epochs, None, cache, partition, device, amp),
              run_trial("frequency_aware", "spectral", False, args.max_epochs, 15, cache, partition, device, amp)]
    selected = max(trials, key=lambda trial: (trial["best"]["val_audio_accuracy"], -trial["best"]["val_loss"]))
    print(f"Selected {selected['name']} at epoch {selected['best']['epoch']} "
          f"with validation accuracy {selected['best']['val_audio_accuracy']:.2%}.", flush=True)

    model, history = fit_all(cache, selected, device, amp)
    diagnostics = {"internal_validation": partition[-1], "memorization_check": tiny,
                   "trials": trials, "selected_trial": selected["name"], "refit_history": history,
                   "baseline_train_clip_accuracy": baseline["training_history"][-1]["train_accuracy"]}
    checkpoint = {"model": model.cpu().state_dict(), "architecture": selected["architecture"],
                  "label_mapping": LABEL_TO_ID, "audio_config": dataset.config,
                  "fitted_membership": membership(training), "training_audio_files": len(training),
                  "training_clips": len(dataset), "epochs": len(history),
                  "precision": "bfloat16 AMP" if amp else "float32", "diagnostics": diagnostics}
    target = root / "models/cnn_optimized.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".pth.tmp")
    torch.save(checkpoint, temp)
    backup(target)
    temp.replace(target)
    print(f"Optimized CNN saved: {target}", flush=True)


if __name__ == "__main__":
    main()
