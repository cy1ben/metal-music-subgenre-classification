"""Generate versioned float32 features and a clip manifest."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from tqdm import tqdm
from common import ROOT, AUDIO_CONFIG, read_csv, write_csv, validate_metadata, validate_groups, resolve_audio
from audio_utils import load_audio, audio_clips, feature_matrix

def preprocess(root=ROOT, limit=0, config=None):
    root = Path(root).resolve()
    config = dict(config or AUDIO_CONFIG)
    rows = read_csv(root / 'data/metadata.csv')
    validate_metadata(rows, root)
    validate_groups(rows)
    if limit:
        rows = rows[:limit]
    run_dir = root / 'data/processed' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True)
    manifest, failures, silent = [], [], []
    for row in tqdm(rows, desc='Audio'):
        try:
            audio = load_audio(resolve_audio(root, row['audio_path']), config)
            song_clips = []
            silent_starts = []
            for start, clip in audio_clips(audio, config, silent_starts=silent_starts):
                token = row['record_id'] + row['audio_path'] + str(start)
                clip_id = hashlib.sha256(token.encode()).hexdigest()[:24]
                mel, mfcc = feature_matrix(clip, config)
                mel_path = run_dir / f'{clip_id}_mel.npy'
                mfcc_path = run_dir / f'{clip_id}_mfcc.npy'
                np.save(mel_path, mel, allow_pickle=False)
                np.save(mfcc_path, mfcc, allow_pickle=False)
                song_clips.append(dict(clip_id=clip_id, record_id=row['record_id'], genre=row['genre'],
                    artist=row['artist'], title=row['title'], split=row['split'], audio_path=row['audio_path'],
                    source_group=row.get('source_group', ''),
                    start_seconds=start / config['sample_rate'], mel_path=mel_path.relative_to(root).as_posix(),
                    mfcc_path=mfcc_path.relative_to(root).as_posix()))
            for start in silent_starts:
                silent.append(dict(audio_path=row['audio_path'], start_seconds=start / config['sample_rate']))
            if not song_clips:
                raise ValueError('No audio clips passed the silence check.')
            manifest.extend(song_clips)
        except Exception as error:
            reason = f'{type(error).__name__}: {error!r}'
            failures.append(dict(audio_path=row['audio_path'], reason=reason))
            tqdm.write(f"Failed: {row['audio_path']}: {reason}")
    write_csv(run_dir / 'failures.csv', failures, ['audio_path', 'reason'])
    write_csv(run_dir / 'silent_clips.csv', silent, ['audio_path', 'start_seconds'])
    if not manifest:
        raise ValueError('No valid clips were extracted; existing clips.csv was preserved.')
    if len({r['clip_id'] for r in manifest}) != len(manifest):
        raise ValueError('Duplicate clip IDs.')
    (run_dir / 'audio_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    write_csv(root / 'data/clips.csv', manifest, list(manifest[0]))
    print(f'Clips: {len(manifest)}; silent clips skipped: {len(silent)}; failed files: {len(failures)}; run: {run_dir}')
    return manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--limit', type=int, default=0, help='Smoke test only; creates a subset manifest.')
    args = parser.parse_args()
    preprocess(args.project_root, args.limit)

if __name__ == '__main__':
    main()
