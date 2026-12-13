"""Train a random forest on the project's pooled MFCC features."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.ensemble import RandomForestClassifier

from common import LABEL_TO_ID, ROOT, backup, membership
from dataset import feature_config
from knn import load_features


def train_random_forest(root=ROOT, trees=200, max_depth=None, seed=42, jobs=-1):
    """Fit on the training split and return the path to the saved bundle."""
    root = Path(root).resolve()
    target = root / "models" / "random_forest.joblib"
    target.parent.mkdir(parents=True, exist_ok=True)

    model = RandomForestClassifier(
        n_estimators=trees, max_depth=max_depth, random_state=seed, n_jobs=jobs
    )

    # Use a private split index because the shared loader rebuilds it.
    with TemporaryDirectory(prefix="forest-", dir=target.parent) as temp_dir:
        scratch = Path(temp_dir)
        features, labels, rows = load_features(
            root / "data/clips.csv", scratch / "splits.csv", root, "train"
        )
        if len(set(labels)) < 2:
            raise ValueError("Random forest needs training clips from at least two genres.")
        print(f"Fitting random forest on {len(rows)} training clips.", flush=True)
        model.fit(features, labels)
        bundle = {
            "model": model,
            "label_mapping": dict(LABEL_TO_ID),
            "audio_config": feature_config(root, rows),
            "fitted_membership": membership(rows),
        }
        staged_model = scratch / target.name
        joblib.dump(bundle, staged_model)
        backup(target)
        staged_model.replace(target)

    print(f"Random forest saved: {target}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--trees", type=int, default=200, help="Number of trees.")
    parser.add_argument("--max-depth", type=int, help="Maximum depth of each tree.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel workers (-1 uses all CPUs).")
    args = parser.parse_args()
    train_random_forest(args.project_root, args.trees, args.max_depth, args.seed, args.jobs)


if __name__ == "__main__":
    main()
