"""Compare KNN and CNN on the same explicitly assigned independent test set."""
import argparse
from collections import defaultdict
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from common import ROOT, GENRES, validate_mapping, write_csv, backup, read_csv, validate_test_membership
from dataset import MetalDataset
from knn import load_features
from predict import load_model

def report(name, truth, probabilities, rows, root):
    predicted = probabilities.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, labels=list(range(10)), average='macro', zero_division=0)
    groups = defaultdict(list)
    targets = {}
    for row, target, vector in zip(rows, truth, probabilities):
        groups[row['record_id']].append(vector)
        if row['record_id'] in targets and targets[row['record_id']] != int(target):
            raise ValueError('A song has conflicting genre labels; resolve annotation before evaluation.')
        targets[row['record_id']] = int(target)
    song_truth, song_predicted = [], []
    for key, vectors in groups.items():
        song_truth.append(targets[key])
        song_predicted.append(int(np.mean(vectors, axis=0).argmax()))
    per_class = classification_report(truth, predicted, labels=list(range(10)), target_names=GENRES, zero_division=0, output_dict=True)
    per_rows = []
    for genre in GENRES:
        per_rows.append(dict(genre=genre, **per_class[genre]))
    write_csv(root / f'results/{name}_per_class.csv', per_rows, list(per_rows[0]))
    matrix = confusion_matrix(truth, predicted, labels=list(range(10)))
    figure, axis = plt.subplots(figsize=(11, 9))
    axis.imshow(matrix, cmap='Blues')
    for i in range(10):
        for j in range(10):
            axis.text(j, i, str(matrix[i, j]), ha='center', va='center')
    axis.set_xticks(range(10), GENRES, rotation=75, ha='right')
    axis.set_yticks(range(10), GENRES)
    axis.set_xlabel('Predicted')
    axis.set_ylabel('True')
    figure.tight_layout()
    target = root / f'results/{name}_confusion_matrix.png'
    backup(target)
    figure.savefig(target)
    plt.close(figure)
    return dict(model=name, accuracy=accuracy_score(truth, predicted), macro_precision=precision,
                macro_recall=recall, macro_f1=f1, song_accuracy=accuracy_score(song_truth, song_predicted),
                clips=len(rows), songs=len(groups))

def evaluate(root=ROOT):
    root = Path(root)
    if not any(row.get('split') == 'test' for row in read_csv(root / 'data/metadata.csv')):
        raise ValueError('No independent Testing Set is assigned in metadata.csv. Evaluation was not performed.')
    data = MetalDataset(root / 'data/clips.csv', root / 'data/splits.csv', 'test', root)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cnn, config = load_model(root / 'models/best_cnn.pth', device)
    bundle = joblib.load(root / 'models/knn.joblib')
    checkpoint = torch.load(root / 'models/best_cnn.pth', map_location='cpu', weights_only=True)
    validate_test_membership(data.rows, checkpoint['fitted_membership'])
    validate_test_membership(data.rows, bundle['fitted_membership'])
    validate_mapping(bundle['label_mapping'])
    if config != data.config or bundle['audio_config'] != config:
        raise ValueError('Test and model audio configurations differ.')
    truth, vectors = [], []
    with torch.inference_mode():
        for x, y in DataLoader(data, batch_size=8, shuffle=False, num_workers=0):
            truth.extend(y.tolist())
            vectors.extend(cnn(x.to(device)).softmax(1).cpu().numpy())
    x, y, rows = load_features(root / 'data/clips.csv', root / 'data/splits.csv', root, 'test')
    if [r['clip_id'] for r in rows] != [r['clip_id'] for r in data.rows] or not np.array_equal(y, truth):
        raise ValueError('CNN and KNN testing rows differ.')
    knn_probabilities = np.zeros((len(x), 10))
    probabilities = bundle['model'].predict_proba(bundle['scaler'].transform(x))
    knn_probabilities[:, bundle['model'].classes_.astype(int)] = probabilities
    results = [report('cnn', truth, np.asarray(vectors), rows, root), report('knn', truth, knn_probabilities, rows, root)]
    write_csv(root / 'results/model_comparison.csv', results, list(results[0]))
    print(results)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.project_root)

if __name__ == '__main__':
    main()
