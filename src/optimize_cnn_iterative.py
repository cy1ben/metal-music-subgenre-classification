"""Iterate on CNN recipes using artist-disjoint validation and a frozen test set."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from augmentation import SpecAugment
from cnn_optimized import SpectralEnsemble, make_spectral_cnn
from common import AUDIO_CONFIG, GENRES, LABEL_TO_ID, ROOT, identity, membership, read_csv, validate_test_membership
from dataset import MetalDataset
from optimize_cnn_group_cv import make_folds, metrics, summarize, test_scores, validate
from train_cnn_optimized import BATCH, LR, WEIGHT_DECAY, batch_data, cache_training, set_seed, train_epoch


CHECKPOINT = "cnn_optimized_15s_12clips_cleaned_v4.pth"
REPORT = "cnn_15s_12_cleaned_iterative.json"
MODEL_KEY = "cnn_iterative"
MIN_GAIN = 0.005
PATIENCE = 2
BASELINE_RECIPES = (
    ("mild_specaugment", "spectral", 73, 8, 0.4),
    ("group_norm", "spectral_group", 113, 6, 0.0),
)


@dataclass(frozen=True)
class Recipe:
    name: str
    architecture: str
    seed: int
    clip_epochs: int
    mask_probability: float = 0.0
    song_epochs: int = 0
    mixup: float = 0.0
    lr_factor: float = 1.0


@dataclass
class Trial:
    recipe: Recipe
    fit: Recipe
    scores: np.ndarray
    best: dict
    validation_history: list


def group_clips(owners, indices):
    groups = defaultdict(list)
    for index in indices.cpu().tolist():
        groups[owners[index]].append(index)
    if min(map(len, groups.values())) < 3:
        raise ValueError("Song training requires at least three clips per song.")
    return [np.asarray(group) for group in groups.values()]


def train_song_epoch(model, optimizer, cache, groups, rng, augment, device, amp):
    model.train()
    sampled = [rng.choice(groups[index], size=3, replace=False) for index in rng.permutation(len(groups))]
    indices = torch.from_numpy(np.asarray(sampled)).to(cache[0].device)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    for songs in indices.split(BATCH // 2):
        x, y = batch_data(cache, songs.flatten(), device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(augment(x)).float()
            clip_scores = logits.view(len(songs), 3, len(GENRES)).log_softmax(2)
            song_scores = clip_scores.logsumexp(1) - math.log(3)
            song_loss = nn.functional.nll_loss(song_scores, y[::3])
            clip_loss = nn.functional.cross_entropy(logits, y)
            loss = (song_loss + clip_loss) / 2
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(songs)
        correct += (song_scores.detach().argmax(1) == y[::3]).sum()
    if not loss_sum.isfinite().item():
        raise ValueError("Non-finite song training loss.")
    return loss_sum.item() / len(groups), correct.item() / len(groups)


def fit_epochs(recipe, cache, indices, owners, device, amp):
    set_seed(recipe.seed)
    model = make_spectral_cnn(recipe.architecture, len(GENRES)).to(
        device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(recipe.seed)
    rng = np.random.default_rng(recipe.seed)
    augment = SpecAugment(frequency_mask=8, time_mask=24, probability=recipe.mask_probability)
    if recipe.mask_probability == 0:
        augment = nn.Identity()
    for epoch in range(1, recipe.clip_epochs + 1):
        lr = LR * recipe.lr_factor * 0.5 ** (int(epoch >= 6) + int(epoch >= 9))
        optimizer.param_groups[0]["lr"] = lr
        loss, accuracy = train_epoch(model, optimizer, cache, indices, generator, augment,
                                     device, amp, mixup=recipe.mixup)
        yield model, {"stage": "clip", "epoch": epoch, "lr": lr, "loss": loss, "accuracy": accuracy}
    if recipe.song_epochs:
        groups = group_clips(owners, indices)
        for epoch in range(1, recipe.song_epochs + 1):
            lr = LR * 0.25 * 0.5 ** (epoch - 1)
            optimizer.param_groups[0]["lr"] = lr
            loss, accuracy = train_song_epoch(model, optimizer, cache, groups, rng, augment, device, amp)
            yield model, {"stage": "song", "epoch": epoch, "lr": lr, "loss": loss, "accuracy": accuracy}


def cross_validate(recipe, cache, owners, folds, targets, device, amp, fixed_epoch=False):
    predictions = {}
    for fold_number, (fit, val, clip_owners, songs, _) in enumerate(folds, start=1):
        for model, row in fit_epochs(recipe, cache, fit, owners, device, amp):
            stage, epoch = row["stage"], row["epoch"]
            if stage == "clip" and (recipe.song_epochs or epoch < 3 or (fixed_epoch and epoch != recipe.clip_epochs)):
                continue
            key = (stage, epoch)
            if key not in predictions:
                predictions[key] = np.zeros((len(targets), len(GENRES)), dtype=np.float64)
            scores, _ = validate(model, cache, val, clip_owners, len(songs), device, amp)
            predictions[key][songs] = scores
        score = metrics(scores, targets[songs])["macro_recall"]
        print(f"{recipe.name}, fold {fold_number}/5, final macro recall {score:.2%}.", flush=True)
    history = [{"stage": stage, "epoch": epoch, **metrics(scores, targets)}
               for (stage, epoch), scores in predictions.items()]
    best = max(history, key=lambda row: (row["macro_recall"], -row["epoch"]))
    scores = predictions[(best["stage"], best["epoch"])]
    if best["stage"] == "clip":
        selected = replace(recipe, clip_epochs=best["epoch"])
    else:
        selected = replace(recipe, song_epochs=best["epoch"])
    print(f"{recipe.name}: pooled validation macro recall {best['macro_recall']:.2%}.", flush=True)
    return Trial(recipe, selected, scores, best, history)


def select(trials, targets):
    best = None
    for size in range(1, min(3, len(trials)) + 1):
        for choices in combinations(trials, size):
            score = metrics(np.mean([trial.scores for trial in choices], axis=0), targets)
            if best is None or score["macro_recall"] > best[0]["macro_recall"]:
                best = score, choices
    return best


def next_round(number, trials):
    if number == 1:
        return (Recipe("multiscale", "spectral_multiscale", 97, 8, mask_probability=0.4),
                Recipe("temporal_context", "spectral_temporal", 131, 8))
    clip_trials = sorted((trial for trial in trials if not trial.fit.song_epochs),
                         key=lambda trial: trial.best["macro_recall"], reverse=True)
    if number == 2:
        warm = clip_trials[0].fit
        return (replace(warm, name=warm.name + "_song", clip_epochs=min(warm.clip_epochs, 6), song_epochs=3),)
    # Each later round introduces an independently initialized, regularized member.
    basis = clip_trials[(number - 3) % min(3, len(clip_trials))].fit
    settings = {
        3: (197, 0.55, 0.15, 1.0),
        4: (239, 0.50, 0.0, 0.8),
        5: (283, 0.30, 0.20, 1.0),
        6: (331, 0.60, 0.0, 0.8),
    }
    seed, mask, mixup, rate = settings[number]
    return (replace(basis, name=f"{basis.name}_seed{seed}", seed=seed, clip_epochs=8,
                    mask_probability=mask, mixup=mixup, lr_factor=rate),)


def optimize(cache, owners, folds, targets, device, amp):
    trials = [cross_validate(Recipe(*item), cache, owners, folds, targets, device, amp, fixed_epoch=True)
              for item in BASELINE_RECIPES]
    baseline = metrics(np.mean([trial.scores for trial in trials], axis=0), targets)
    print(f"Reproduced baseline validation macro recall: {baseline['macro_recall']:.2%}.", flush=True)
    best, selected = select(trials, targets)
    rounds = []
    stale = 0
    for number in range(1, 7):
        previous = best["macro_recall"]
        recipes = next_round(number, trials)
        for recipe in recipes:
            print(f"Round {number}, training {recipe.name}.", flush=True)
            trials.append(cross_validate(recipe, cache, owners, folds, targets, device, amp))
        best, selected = select(trials, targets)
        gain = best["macro_recall"] - previous
        rounds.append({"round": number, "candidates": [recipe.name for recipe in recipes],
                       "selected": [trial.fit.name for trial in selected], "gain": gain, **best})
        stale = stale + 1 if gain + 1e-12 < MIN_GAIN else 0
        print(f"Round {number}: best {best['macro_recall']:.2%}, gain {gain * 100:.2f} percentage points, "
              f"{stale}/{PATIENCE} consecutive rounds below the threshold.", flush=True)
        if stale >= PATIENCE:
            break
    details = {"selection": best, "baseline": baseline, "selected_recipes": [asdict(trial.fit) for trial in selected],
               "minimum_round_gain": MIN_GAIN, "patience": PATIENCE, "rounds": rounds,
               "stopping_reason": "validation_plateau" if stale >= PATIENCE else "candidate_schedule_complete",
               "trials": [{"recipe": asdict(trial.recipe), "best_fit": asdict(trial.fit),
                           "validation_history": trial.validation_history} for trial in trials]}
    return [trial.fit for trial in selected], details


def write_checkpoint(path, recipes, diagnostics, cache, owners, fitted, config, device, amp):
    members, histories = [], {}
    indices = torch.arange(len(owners), device=cache[0].device)
    for recipe in recipes:
        history = []
        for model, row in fit_epochs(recipe, cache, indices, owners, device, amp):
            history.append(row)
            print(f"Full refit {recipe.name}: {row['stage']} epoch {row['epoch']}, "
                  f"accuracy {row['accuracy']:.2%}.", flush=True)
        members.append(model.cpu())
        histories[recipe.name] = history
    diagnostics["refit_history"] = histories
    architecture = "spectral_ensemble" if len(members) > 1 else recipes[0].architecture
    model = SpectralEnsemble(members) if len(members) > 1 else members[0]
    bundle = {"model": model.state_dict(), "architecture": architecture, "song_aggregation": "probability",
              "member_architectures": [recipe.architecture for recipe in recipes], "label_mapping": LABEL_TO_ID,
              "audio_config": config, "fitted_membership": fitted, "training_audio_files": len(fitted["records"]),
              "training_clips": len(owners), "diagnostics": diagnostics}
    temporary = path.with_suffix(".pth.tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)


def check_test(root, metadata, fitted, clips):
    baseline = json.loads((root / "results/cnn_15s_12_cleaned_group_cv.json").read_text(encoding="utf-8"))
    reference = {row["record_id"]: row for row in baseline["song_predictions"]}
    testing = [row for row in metadata if row["split"] == "test"]
    expected = {(genre, group): count for genre in GENRES
                for group, count in (("same_band", 15), ("unseen_band", 35))}
    if ({row["record_id"] for row in testing} != reference.keys()
            or Counter((row["genre"], row["source_group"]) for row in testing) != expected):
        raise ValueError("The fixed 500-song benchmark changed.")
    bands = set(fitted["artists"])
    for row in testing:
        before = reference[row["record_id"]]
        if (any(row[field] != before[field] for field in ("genre", "artist", "title", "source_group"))
                or (identity(row["artist"]) in bands) != (row["source_group"] == "same_band")):
            raise ValueError("The fixed test labels or artist cohorts changed.")
    with TemporaryDirectory(prefix="cnn-iteration-test-") as scratch:
        dataset = MetalDataset(clips, Path(scratch) / "test.csv", "test", root)
    validate_test_membership(dataset.rows, fitted)
    if Counter(row["record_id"] for row in dataset.rows) != {key: row["clips"] for key, row in reference.items()}:
        raise ValueError("The fixed test clip counts changed.")
    return dataset, reference


def run(root):
    checkpoint = root / "models" / CHECKPOINT
    output = root / "results" / REPORT
    if checkpoint.exists() or output.exists():
        raise FileExistsError("The iterative experiment already has published results.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    data = root / "data"
    clips = data / "clips_15s_12.csv"
    metadata = read_csv(data / "metadata.csv")
    training = [row for row in metadata if row["split"] == "train"]
    fitted = membership(training)
    if (len(fitted["records"]) != 2000
            or Counter(row["genre"] for row in training) != {genre: 200 for genre in GENRES}):
        raise ValueError("The cleaned 2,000-song training set changed.")
    with TemporaryDirectory(prefix="cnn-iteration-train-") as scratch:
        train_set = MetalDataset(clips, Path(scratch) / "train.csv", "train", root)
    if membership(train_set.rows) != fitted or len(train_set) != 23988 or train_set.config != AUDIO_CONFIG:
        raise ValueError("The training features do not match the cleaned 12-clip dataset.")
    owners = [row["record_id"] for row in train_set.rows]
    if min(Counter(owners).values()) < 3:
        raise ValueError("The cleaned dataset requires at least three clips per training song.")
    print(f"Caching {len(train_set)} clips on {device}.", flush=True)
    cache = cache_training(train_set, device, amp)
    folds, targets = make_folds(training, train_set.rows, cache[0].device)
    recipes, diagnostics = optimize(cache, owners, folds, targets, device, amp)
    diagnostics["folds"] = [fold[-1] for fold in folds]
    print(f"Validation selected {[recipe.name for recipe in recipes]}. Refit on 2,000 songs.", flush=True)
    write_checkpoint(checkpoint, recipes, diagnostics, cache, owners, fitted, train_set.config, device, amp)
    del cache

    test_set, reference = check_test(root, metadata, fitted, clips)
    print(f"Evaluating the selected CNN on {len(reference)} frozen test songs.", flush=True)
    songs, clip_accuracy = test_scores(checkpoint, test_set, reference, device, model_key=MODEL_KEY)
    group_accuracy, per_genre = summarize(songs)
    report = {"checkpoint": checkpoint.name, "audio_config": train_set.config, "diagnostics": diagnostics,
              "training_songs": len(training), "training_clips": len(train_set), "test_clips": len(test_set),
              "clip_accuracy": clip_accuracy, "group_accuracy": group_accuracy, "per_genre": per_genre,
              "song_predictions": songs}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({group: scores[MODEL_KEY] for group, scores in group_accuracy.items()}), flush=True)
    print(f"Saved {checkpoint} and {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()
