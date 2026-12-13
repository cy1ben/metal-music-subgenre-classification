# Metal Music Subgenre Classification

A CS 441 audio classification project that predicts one of ten subgenres from a complete track. It compares MFCC baselines with convolutional models trained on log-Mel spectrograms. The final temporal CNN ensemble reached **57.00% song accuracy** and **50.29% accuracy on unseen bands** on the cleaned 500-song test set.

## Results

| Model | Same bands (150) | Unseen bands (350) | Overall (500) |
|---|---:|---:|---:|
| Distance-weighted KNN | 57.33% | 34.00% | 41.00% |
| RBF-kernel SVM | 60.00% | 37.71% | 44.40% |
| Random forest | 57.33% | 39.14% | 44.60% |
| Single spectral CNN (v2) | 64.00% | 41.14% | 48.00% |
| Two-member CNN ensemble (v3) | 71.33% | 42.86% | 51.40% |
| Temporal CNN ensemble (v4) | **72.67%** | **50.29%** | **57.00%** |

The fixed v4 recipe trained on the pre-cleanup snapshot scored 56.80% on the same cleaned test set. [Final results and per-genre accuracy](results/cnn_15s_12_cleaned_iterative.md) · [Training data comparison](results/cnn_v4_training_cleanup_ab.md)

## Setup and prediction

Use Python 3.12. In Windows PowerShell, run the following commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/predict.py "C:\path\to\an_audio_file.mp3"
```

For an NVIDIA GPU, install the [appropriate PyTorch build](https://pytorch.org/get-started/locally/) before installing the other dependencies. This project was tested with PyTorch 2.9.1 and CUDA 12.8 on an RTX 4080 SUPER. The inference script uses CUDA when available and falls back to CPU. It accepts MP3, WAV, or FLAC and prints the top three genre scores.

The bundled checkpoint contains three temporal CNNs, their class mapping, and the preprocessing configuration. Each track is decoded to mono at 22,050 Hz and sampled at up to twelve evenly spaced 15-second clips. Features use a 2,048-point FFT, a 512-sample hop, 128 Mel bands, and 40 MFCCs. Clips below an RMS of 0.001 are skipped and short, audible clips are padded. The ensemble averages clip probabilities across models and clips.

## Dataset and evaluation

The cleaned corpus contains 2,000 training songs and 500 test songs, all from independently curated playlists. Each genre has 200 training tracks, 15 same-band test tracks, and 35 unseen-band test tracks. The same-band cohort holds out songs. The unseen-band cohort holds out both songs and bands. CNN model selection used five artist-disjoint folds drawn from the training set.

The [data card](docs/dataset-card.pdf) describes provenance, split design, and limitations. [Track metadata](data/metadata.csv) lists song IDs, labels, project-relative paths, and split assignments. Original recordings, generated arrays, and historical weights are kept outside the Git repository. The checked-in metadata alone cannot regenerate the audio features.

```powershell
.\.venv\Scripts\python.exe src/genre_accuracy.py --cohort unseen_band
.\.venv\Scripts\python.exe src/genre_accuracy.py --cohort same_band --model cnn_iterative
.\.venv\Scripts\python.exe src/paired_test.py
.\.venv\Scripts\python.exe src/smoke_test.py --test-root "$env:TEMP\metal_genre_smoke"
```

The smoke test needs a new directory. It exercises the pipeline using generated audio. It does not use the private dataset.

## Training entry points

Place authorized recordings under `data/raw/<genre>/<artist>/` and provide matching rows in `data/metadata.csv`. Preserve explicit split assignments for a fixed evaluation.

| Entry point | Purpose |
|---|---|
| `src/build_metadata.py` | Discover recordings and preserve annotations for matching paths |
| `src/preprocess.py` | Create versioned feature arrays and the clip manifest |
| `src/knn.py`, `src/kernel_svm.py`, `src/random_forest.py` | Fit the traditional baselines |
| `src/train.py`, `src/evaluate.py` | Run a single-CNN and KNN comparison using explicit train, validation, and test sets |
| `src/optimize_cnn_iterative.py` | Reproduce the course project's final search using the original cleaned 12-clip benchmark |
| `src/compare_training_cleanup.py` | Refit the final recipes against the archived pre-cleanup training data |

The last two commands expect the corresponding historical data and manifests. The cleanup comparison accepts `--archive-data` for the directory containing the old metadata and clip manifests. Run them in a separate copy with unoccupied output paths. Grouped artist validation, silent-clip filtering, and feature generation are in the source tree. Detailed experiments and source citations are described in the linked results and data card.
