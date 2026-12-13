"""KNN on 80-dimensional pooled MFCC features, scaled using training only."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from common import ROOT, LABEL_TO_ID, backup, membership
from dataset import selected_rows, feature_config
from audio_utils import mfcc_vector, frame_count

def load_features(clips_csv, split_csv, root, split):
    rows = selected_rows(clips_csv, split_csv, split)
    config = feature_config(root, rows)
    features, labels = [], []
    for row in rows:
        mfcc = np.load(Path(root) / row['mfcc_path'], allow_pickle=False)
        if mfcc.dtype != np.float32 or mfcc.shape != (40, frame_count(config)):
            raise ValueError(f'Invalid MFCC feature: {row["mfcc_path"]}')
        features.append(mfcc_vector(mfcc))
        labels.append(LABEL_TO_ID[row['genre']])
    return np.asarray(features, dtype=np.float32), np.asarray(labels), rows

def train_knn(root=ROOT, neighbors=7):
    root = Path(root)
    x, y, rows = load_features(root / 'data/clips.csv', root / 'data/splits.csv', root, 'train')
    if not 1 <= neighbors <= len(x):
        raise ValueError(f'K must be between 1 and {len(x)}.')
    scaler = StandardScaler().fit(x)
    model = KNeighborsClassifier(n_neighbors=neighbors, weights='distance')
    model.fit(scaler.transform(x), y)
    target = root / 'models/knn.joblib'
    target.parent.mkdir(parents=True, exist_ok=True)
    backup(target)
    joblib.dump(dict(model=model, scaler=scaler, label_mapping=LABEL_TO_ID,
                     audio_config=feature_config(root, rows), fitted_membership=membership(rows)), target)
    print(f'KNN saved: {target}; training clips={len(x)}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--neighbors', type=int, default=7)
    args = parser.parse_args()
    train_knn(args.project_root, args.neighbors)

if __name__ == '__main__':
    main()
