"""Train an RBF-kernel SVM on the project's pooled MFCC features."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import LABEL_TO_ID, ROOT, backup, membership
from dataset import feature_config
from knn import load_features


def train_kernel_svm(root=ROOT, c=1.0, gamma="scale"):
    """Fit on the training split and return the path to the saved bundle."""
    root = Path(root).resolve()
    target = root / "models" / "kernel_svm.joblib"
    target.parent.mkdir(parents=True, exist_ok=True)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=c, gamma=gamma, cache_size=512)),
    ])

    # The shared loader rebuilds its split index. Use a private copy so
    # training does not rewrite the project's existing splits.csv.
    with TemporaryDirectory(prefix="svm-", dir=target.parent) as temp_dir:
        scratch = Path(temp_dir)
        features, labels, rows = load_features(
            root / "data/clips.csv", scratch / "splits.csv", root, "train"
        )
        if len(set(labels)) < 2:
            raise ValueError("Kernel SVM needs training clips from at least two genres.")
        print(f"Fitting kernel SVM on {len(rows)} training clips.", flush=True)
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

    print(f"Kernel SVM saved: {target}")
    return target


def parse_gamma(value):
    if value in ("scale", "auto"):
        return value
    try:
        gamma = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("gamma must be 'scale', 'auto', or a positive number") from error
    if not 0 < gamma < float("inf"):
        raise argparse.ArgumentTypeError("gamma must be positive and finite")
    return gamma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--c", type=float, default=1.0, help="SVM regularization parameter.")
    parser.add_argument("--gamma", type=parse_gamma, default="scale", help="RBF kernel coefficient.")
    args = parser.parse_args()
    train_kernel_svm(args.project_root, args.c, args.gamma)


if __name__ == "__main__":
    main()
