"""Shared configuration, CSV utilities and identity rules."""
import csv
import hashlib
import re
import shutil
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENRES = ['black_metal', 'death_metal', 'deathcore', 'groove_metal', 'hardcore',
          'melodic_death_metal', 'metalcore', 'nu_metal', 'progressive_metal', 'thrash_metal']
LABEL_TO_ID = {name: i for i, name in enumerate(GENRES)}
AUDIO_CONFIG = dict(sample_rate=22050, clip_seconds=15.0, clips_per_song=12,
                    n_fft=2048, hop_length=512, n_mels=128, n_mfcc=40,
                    min_clip_rms=0.001)
EXTENSIONS = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.aiff', '.aif', '.wma', '.opus'}

def identity(value):
    value = unicodedata.normalize('NFKD', str(value)).casefold()
    return ''.join(c for c in value if c.isalnum())

def genre_name(value):
    value = re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')
    if value not in GENRES:
        raise ValueError(f'Unsupported genre: {value}')
    return value

def split_name(value):
    value = str(value or '').strip().lower()
    value = {'training': 'train', 'validation': 'val', 'valid': 'val', 'testing': 'test'}.get(value, value)
    if value not in ('', 'train', 'val', 'test'):
        raise ValueError(f'Invalid split: {value}')
    return value

def record_key(artist, title):
    return hashlib.sha256((identity(artist) + '|' + identity(title)).encode()).hexdigest()[:20]

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def backup(path):
    path = Path(path)
    if path.is_file():
        target = path.parent / 'backups' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + path.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def resolve_audio(root, relative):
    path = Path(relative)
    if path.is_absolute():
        raise ValueError(f'Expected project-relative path: {relative}')
    result = (Path(root) / path).resolve()
    result.relative_to(Path(root).resolve())
    return result

def validate_metadata(rows, root):
    if not rows:
        raise ValueError('Metadata is empty.')
    ids = {}
    paths = set()
    for row in rows:
        for key in ('record_id', 'genre', 'artist', 'title', 'audio_path'):
            if not row.get(key, '').strip():
                raise ValueError(f'Missing {key}: {row}')
        row['genre'] = genre_name(row['genre'])
        row['split'] = split_name(row.get('split'))
        song = record_key(row['artist'], row['title'])
        if row['record_id'] in ids and ids[row['record_id']] != song:
            raise ValueError('record_id maps to multiple songs.')
        ids[row['record_id']] = song
        path = resolve_audio(root, row['audio_path'])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path in paths:
            raise ValueError(f'Duplicate audio path: {path}')
        paths.add(path)

def validate_groups(rows):
    groups = {}
    for row in rows:
        split = split_name(row.get('split'))
        if not split:
            continue
        # Train/validation artists remain group-disjoint. A controlled test
        # cohort may reuse a training artist only when explicitly marked as
        # same_band; song and record identities are always disjoint.
        keys = [('record', row['record_id'])]
        artist_key = ('artist', identity(row['artist']))
        if artist_key in groups and groups[artist_key] != split:
            previous = groups[artist_key]
            same_band_test = split == 'test' and row.get('source_group') == 'same_band'
            reverse_same_band_test = previous == 'test' and row.get('source_group') == 'same_band'
            if not (same_band_test or reverse_same_band_test):
                raise ValueError(f'Data leakage: {artist_key} belongs to {previous} and {split}')
        else:
            groups[artist_key] = split
        if row.get('title'):
            keys.append(('song', record_key(row['artist'], row['title'])))
        for key in keys:
            if key in groups and groups[key] != split:
                raise ValueError(f'Data leakage: {key} belongs to {groups[key]} and {split}')
            groups[key] = split

def validate_mapping(mapping):
    if mapping != LABEL_TO_ID:
        raise ValueError('Checkpoint label mapping differs from the project mapping.')

def membership(rows):
    return dict(artists=sorted({identity(r['artist']) for r in rows}),
                records=sorted({r['record_id'] for r in rows}))

def validate_test_membership(test_rows, fitted_membership):
    current = membership(test_rows)
    overlapping_records = set(current['records']) & set(fitted_membership['records'])
    if overlapping_records:
        raise ValueError('Testing overlaps songs used for model fitting/selection: records')
    test_artists = set(current['artists'])
    fitted_artists = set(fitted_membership['artists'])
    allowed_same_band = {
        identity(row['artist']) for row in test_rows
        if row.get('source_group') == 'same_band'
    }
    unexpected_artists = (test_artists & fitted_artists) - allowed_same_band
    if unexpected_artists:
        raise ValueError('Testing overlaps fitted artists outside the controlled same_band cohort.')
