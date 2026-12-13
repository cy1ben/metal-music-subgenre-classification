"""Scan raw audio while preserving manual annotations and split assignments."""
import argparse
from pathlib import Path
from common import (ROOT, EXTENSIONS, genre_name, read_csv, write_csv,
                    record_key, validate_metadata, validate_groups)

def read_tags(path):
    from mutagen import File
    try:
        tags = File(path, easy=True)
        if tags is not None:
            return str(tags.get('artist', [''])[0]), str(tags.get('title', [''])[0]), str(tags.get('album', [''])[0])
    except Exception:
        pass
    return '', '', ''

def build_metadata(root=ROOT):
    root = root.resolve()
    target = root / 'data/metadata.csv'
    existing = read_csv(target) if target.exists() else []
    by_path = {}
    for row in existing:
        path = (row.get('audio_path') or row.get('filepath') or '').replace('\\', '/')
        if path in by_path:
            raise ValueError(f'Duplicate metadata path: {path}')
        by_path[path] = row
    rows = []
    for path in sorted((root / 'data/raw').rglob('*')):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        parts = path.relative_to(root / 'data/raw').parts
        if len(parts) < 3:
            raise ValueError(f'Expected genre/artist/audio layout: {path}')
        row = dict(by_path.pop(relative, {}))
        # Folder names preserve dataset annotations; tags are only a fallback.
        row['artist'] = row.get('artist') or parts[1]
        row['title'] = row.get('title') or path.stem
        row['genre'] = genre_name(row.get('genre') or parts[0])
        row['record_id'] = row.get('record_id') or record_key(row['artist'], row['title'])
        row['audio_path'] = relative
        row['split'] = row.get('split', '')
        rows.append(row)
    if by_path:
        raise FileNotFoundError(f'Existing metadata references missing files: {list(by_path)[:5]}')
    validate_metadata(rows, root)
    validate_groups(rows)
    fields = ['record_id', 'genre', 'artist', 'title', 'audio_path', 'split']
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    write_csv(target, rows, fields)
    duplicates = len(rows) - len({row['record_id'] for row in rows})
    print(f'Metadata: {len(rows)} rows; repeated song IDs across labels: {duplicates}')
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    args = parser.parse_args()
    build_metadata(args.project_root)

if __name__ == '__main__':
    main()
