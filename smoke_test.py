"""Run isolated integration and leakage regression tests without touching raw data."""
import argparse
import importlib
import json
import shutil
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from common import ROOT, GENRES, LABEL_TO_ID, AUDIO_CONFIG, read_csv, write_csv, validate_groups, membership, validate_test_membership
from audio_utils import audio_clips, feature_matrix, frame_count, mfcc_vector
from build_metadata import build_metadata
from dataset import prepare_metadata, make_splits, MetalDataset, assign_splits
from augmentation import SpecAugment
from preprocess import preprocess
from knn import train_knn
from train import train
from evaluate import evaluate
from predict import predict

def expect_error(function, message):
    try:
        function()
    except (ValueError, FileNotFoundError):
        print(f'Expected rejection passed: {message}')
        return
    raise AssertionError(message)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.test_root.resolve()
    if root.exists():
        raise ValueError('Use a new empty test directory.')
    root.mkdir(parents=True)
    torch.set_num_threads(2)
    for name in ('common', 'audio_utils', 'build_metadata', 'preprocess', 'dataset', 'augmentation', 'knn', 'cnn', 'test_cnn', 'train', 'evaluate', 'predict'):
        importlib.import_module(name)
    sr = AUDIO_CONFIG['sample_rate']
    random = np.random.default_rng(42)
    # Two training artists and independent validation/test artists per class.
    for label, genre in enumerate(GENRES):
        for artist in range(4):
            path = root / 'data/raw' / genre / f'Artist_{label}_{artist}' / 'Synthetic.wav'
            path.parent.mkdir(parents=True, exist_ok=True)
            time = np.arange(sr * 2) / sr
            wave = 0.1 * np.sin(2 * np.pi * (150 + label * 100) * time)
            wave += random.normal(0, 0.003, len(time))
            sf.write(path, wave, sr)
    metadata = build_metadata(root)
    for row in metadata:
        number = int(row['artist'].split('_')[-1])
        row['split'] = ['train', 'train', 'val', 'test'][number]
        row['manual_note'] = 'Preserve this annotation'
    write_csv(root / 'data/metadata.csv', metadata, list(metadata[0]))
    first_ids = {r['audio_path']: r['record_id'] for r in metadata}
    metadata = build_metadata(root)
    assert all(r['record_id'] == first_ids[r['audio_path']] and r['manual_note'] for r in metadata)
    metadata = prepare_metadata(root)
    validate_groups(metadata)
    expect_error(lambda: validate_test_membership(metadata[:1], membership(metadata)), 'test artist used in fitted model')
    no_test_root = root / 'no_test_check'
    write_csv(no_test_root / 'data/metadata.csv', [dict(r, split='train') for r in metadata], list(metadata[0]))
    expect_error(lambda: evaluate(no_test_root), 'no Testing Set')
    expect_error(lambda: validate_groups([
        dict(record_id='a', artist='Same Band', title='Song 1', split='train'),
        dict(record_id='b', artist='same-band', title='Song 2', split='test')]), 'artist leakage')
    expect_error(lambda: validate_groups([
        dict(record_id='a', artist='Band 1', split='train'),
        dict(record_id='a', artist='Band 2', split='test')]), 'record leakage')
    unassigned = [dict(r, split='') for r in metadata]
    assign_splits(unassigned)
    assert not any(r['split'] == 'test' for r in unassigned)
    explicit_train = [dict(r, split='train') for r in metadata]
    expect_error(lambda: assign_splits(explicit_train), 'immutable explicit training membership')
    silent = np.zeros(sr, dtype=np.float32)
    assert not list(audio_clips(silent, AUDIO_CONFIG))
    short = random.normal(0, 0.01, sr).astype(np.float32)
    clips = list(audio_clips(short, AUDIO_CONFIG))
    assert len(clips) == 1 and len(clips[0][1]) == sr * 15
    long = random.normal(0, 0.01, sr * 30).astype(np.float32)
    assert len(list(audio_clips(long, AUDIO_CONFIG))) == AUDIO_CONFIG['clips_per_song']
    mel, mfcc = feature_matrix(clips[0][1])
    assert mel.shape == (128, 646) and mfcc.shape == (40, 646)
    assert mel.dtype == mfcc.dtype == np.float32
    assert mfcc_vector(mfcc).shape == (80,)
    augment = SpecAugment(probability=1).eval()
    x = torch.randn(4, 1, 128, 646)
    assert torch.equal(x, augment(x))
    augment.train()
    assert augment(x).shape == x.shape
    # A valid path with undecodable content exercises failure reporting.
    bad = root / 'data/raw/black_metal/Bad Artist/Broken.wav'
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b'not an audio file')
    metadata.append(dict(record_id='corrupt', genre='black_metal', artist='Bad Artist', title='Broken', audio_path=bad.relative_to(root).as_posix(), split='train', manual_note='corrupt fixture'))
    write_csv(root / 'data/metadata.csv', metadata, list(metadata[0]))
    manifest = preprocess(root)
    assert len(manifest) == 40
    make_splits(root / 'data/clips.csv', root / 'data/splits.csv')
    data = MetalDataset(root / 'data/clips.csv')
    assert data.label_to_id == LABEL_TO_ID and data[0][0].shape == (1, 128, 646)
    train_knn(root)
    expect_error(lambda: train_knn(root, neighbors=1000), 'K exceeds training size')
    train(root, epochs=1, batch_size=4)
    result = evaluate(root)
    assert len(result) == 2 and all(r['clips'] == 10 for r in result)
    # Explicit labels in classification_report must support absent classes.
    from evaluate import report
    small = report('absent_class_check', [0], np.eye(10, dtype=np.float32)[[0]],
                   [dict(record_id='one')], root)
    assert small['accuracy'] == 1.0
    probability = predict(root / manifest[0]['audio_path'], root / 'models/best_cnn.pth')
    assert probability.shape == (10,) and np.isclose(probability.sum(), 1)
    from test_cnn import main as test_cnn
    test_cnn()
    # Verify real MP3 decoding and uniform sampling in an isolated manifest.
    manifest_path = ROOT / 'data/metadata.csv'
    actual_rows = read_csv(manifest_path) if manifest_path.is_file() else []
    row = next((dict(item) for item in actual_rows if (ROOT / item['audio_path']).is_file()), None)
    if row is not None:
        real_root = root / 'real_audio_check'
        audio = ROOT / row['audio_path']
        target = real_root / row['audio_path']
        target.parent.mkdir(parents=True)
        shutil.copy2(audio, target)
        write_csv(real_root / 'data/metadata.csv', [row], list(row))
        actual_clips = preprocess(real_root)
        assert 1 <= len(actual_clips) <= AUDIO_CONFIG['clips_per_song']
        print(f'Real audio passed: {audio}; clips={len(actual_clips)}')
    summary = dict(status='passed', device='cuda' if torch.cuda.is_available() else 'cpu',
        audio_config=AUDIO_CONFIG, mel_shape=[128, 646], mfcc_shape=[40, 646],
        synthetic_clips=len(manifest), evaluation=result)
    (root / 'test_results.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
