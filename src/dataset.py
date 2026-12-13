"""Shared label mapping, artist-group splits and feature loading."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit
from common import (ROOT, GENRES, LABEL_TO_ID, identity, read_csv, write_csv,
                    validate_metadata, validate_groups, split_name)
from audio_utils import normalize_mel, frame_count

def assign_splits(rows, seed=42, val_ratio=0.2):
    validate_groups(rows)
    explicit = {}
    for row in rows:
        row['split'] = split_name(row.get('split'))
        if row['split']:
            explicit[identity(row['artist'])] = row['split']
    for row in rows:
        group = identity(row['artist'])
        row['split'] = explicit.get(group, row['split']) or 'train'
    if not any(r['split'] == 'val' for r in rows):
        # Explicit training membership is immutable. Only unassigned artists
        # may be moved to validation.
        eligible = [i for i, r in enumerate(rows) if r['split'] == 'train' and identity(r['artist']) not in explicit]
        if len({identity(rows[i]['artist']) for i in eligible}) < 2:
            raise ValueError('Need at least two unassigned training artists to create validation. Assign val explicitly.')
        groups = [identity(rows[i]['artist']) for i in eligible]
        labels = [rows[i]['genre'] for i in eligible]
        splitter = GroupShuffleSplit(n_splits=128, test_size=val_ratio, random_state=seed)
        best_score, best_val = float('inf'), None
        totals = {g: labels.count(g) for g in GENRES}
        for train_ids, val_ids in splitter.split(eligible, labels, groups):
            score = 0.0
            val_labels = [labels[i] for i in val_ids]
            for genre, total in totals.items():
                if total:
                    score += abs(val_labels.count(genre) / total - val_ratio)
            if score < best_score:
                best_score = score
                best_val = val_ids
        for position in best_val:
            rows[eligible[position]]['split'] = 'val'
    validate_groups(rows)
    for required in ('train', 'val'):
        if not any(row['split'] == required for row in rows):
            raise ValueError(f'Empty {required} split.')
    return rows

def prepare_metadata(root=ROOT, seed=42):
    root = Path(root)
    path = root / 'data/metadata.csv'
    rows = read_csv(path)
    validate_metadata(rows, root)
    assign_splits(rows, seed)
    write_csv(path, rows, list(rows[0]))
    return rows

def make_splits(clips_csv, output_csv, seed=42):
    clips_csv, output_csv = Path(clips_csv), Path(output_csv)
    root = clips_csv.resolve().parents[1]
    metadata = read_csv(root / 'data/metadata.csv')
    validate_metadata(metadata, root)
    validate_groups(metadata)
    lookup = {row['audio_path']: row for row in metadata}
    clips = read_csv(clips_csv)
    if not clips:
        raise ValueError('clips.csv is empty; run preprocessing first.')
    output = []
    seen = set()
    for clip in clips:
        if clip['clip_id'] in seen:
            raise ValueError('Duplicate clip ID.')
        seen.add(clip['clip_id'])
        original = lookup.get(clip['audio_path'])
        if original is None or original['record_id'] != clip['record_id']:
            raise ValueError('Stale clip manifest; rerun preprocessing.')
        if (clip['genre'], clip['artist'], clip.get('title')) != (original['genre'], original['artist'], original['title']):
            raise ValueError('Clip labels differ from metadata; rerun preprocessing.')
        if clip.get('split') and clip['split'] != original['split']:
            raise ValueError('Clip split differs from metadata; rerun preprocessing.')
        if not original['split']:
            raise ValueError('Assign metadata splits before preprocessing.')
        output.append(dict(clip_id=clip['clip_id'], record_id=clip['record_id'], genre=clip['genre'],
                           artist=clip['artist'], split=original['split'],
                           source_group=original.get('source_group', '')))
    if not any(row['split'] == 'train' for row in output):
        raise ValueError('No processed clips in train.')
    if not any(row['split'] == 'val' for row in output) and not any(row['split'] == 'test' for row in output):
        raise ValueError('No validation or independent testing clips in the processed data.')
    validate_groups(output)
    write_csv(output_csv, output, list(output[0]))
    return output

def selected_rows(clips_csv, split_csv, split):
    root = Path(clips_csv).resolve().parents[1]
    # Regenerate from authoritative metadata, rejecting stale manifests.
    splits = make_splits(clips_csv, split_csv)
    allowed = {r['clip_id'] for r in splits if r['split'] == split}
    rows = [r for r in read_csv(clips_csv) if r['clip_id'] in allowed]
    if not rows:
        raise ValueError(f'No {split} set available. Explicitly prepare independent test artists before testing.')
    return rows

def feature_config(root, rows):
    configs = []
    for parent in {str(Path(r['mel_path']).parent) for r in rows}:
        configs.append(json.loads((Path(root) / parent / 'audio_config.json').read_text(encoding='utf-8')))
    if not configs or any(config != configs[0] for config in configs):
        raise ValueError('Mixed or missing audio configuration.')
    return configs[0]

class MetalDataset(Dataset):
    def __init__(self, clips_csv, split_csv=None, split='train', root=None):
        self.root = Path(root or Path(clips_csv).resolve().parents[1])
        self.rows = selected_rows(clips_csv, split_csv or self.root / 'data/splits.csv', split)
        self.label_to_id = dict(LABEL_TO_ID)
        self.config = feature_config(self.root, self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        mel = np.load(self.root / row['mel_path'], allow_pickle=False)
        if mel.dtype != np.float32 or mel.shape != (128, frame_count(self.config)) or not np.isfinite(mel).all():
            raise ValueError(f'Invalid mel file: {row["mel_path"]}')
        return torch.from_numpy(normalize_mel(mel)[None]), LABEL_TO_ID[row['genre']]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    rows = prepare_metadata(args.project_root, args.seed)
    print({split: sum(r['split'] == split for r in rows) for split in ('train', 'val', 'test')})
    if not args.metadata_only:
        make_splits(args.project_root / 'data/clips.csv', args.project_root / 'data/splits.csv')

if __name__ == '__main__':
    main()
