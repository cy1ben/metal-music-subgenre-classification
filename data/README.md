# Metal subgenre dataset

Download the ten [MP3 archives](https://github.com/cy1ben/metal-music-subgenre-classification/releases/tag/dataset-15s-12)
from GitHub Releases. Each ZIP contains 250 original recordings for one subgenre. Extract the ZIPs at the
repository root to restore `data/raw/<genre>/<artist>/` exactly as referenced in the song metadata.

The cleaned dataset contains 2,000 training songs and 500 test songs. Each genre has 200 training songs,
15 test songs by bands represented in training, and 35 test songs by unseen bands.

| File | Contents |
|---|---|
| [metadata.csv](metadata.csv) | The 2,500 songs with labels, split assignments, and relative MP3 paths |
| [clips_15s_12.csv](clips_15s_12.csv) | The 29,980 clips used for the final cleaned benchmark |
| [splits_15s_12.csv](splits_15s_12.csv) | Matching train/test assignments for each clip |
| [archive_index.csv](archive_index.csv) | The ZIP filename, genre, number of songs, byte count, and SHA-256 for each archive |
| [SHA256SUMS.txt](SHA256SUMS.txt) | Archive checksums for tools such as sha256sum |

Use `python src/preprocess.py` to regenerate the log-Mel and MFCC arrays from the extracted audio.
It writes a new run directory and a matching `data/clips.csv` for the training tools.
The archived clip manifest documents the exact final benchmark's clip positions and saved paths.
See the [data card](../docs/dataset-card.pdf) for collection details and dataset limitations.
