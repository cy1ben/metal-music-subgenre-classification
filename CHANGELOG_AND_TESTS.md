# Changes and verification

## Final 12-clip benchmark

- The cleaned dataset has 2,000 training songs, 500 held-out songs, and ten genres. Data cleanup resolved 20 conflicting training entries, replaced 43 unsuitable test recordings, and filtered 16 near-silent clips.
- The final temporal CNN ensemble consists of three members fitted on the full training partition. The model recipes were selected using five artist-disjoint training folds.
- The final ensemble scored 285/500 (57.00%) on the cleaned test set and 176/350 (50.29%) on unseen bands. The earlier two-member CNN scored 257/500 on the same test set.
- With a fixed CNN recipe, pre-cleanup training scored 284/500 on that benchmark. Both snapshots scored 258/457 on the songs present in both releases.

## Repository preparation

- Published source, project-relative track metadata, the data card, experiment results, and the final checkpoint.
- Updated the default predictor and per-genre report command to find the final model and benchmark in a clean checkout.
- Updated the isolated smoke test for the current silence threshold and 12-clip configuration.
- Made the historical comparison accept an explicit archive path so it does not depend on an absolute path from the original workstation.

## Verification

- The isolated integration test built metadata and features for 40 synthetic tracks, rejected a corrupt audio file, trained and evaluated a KNN and a single CNN, and verified CUDA forward/backward and saved-model inference.
- The per-genre CLI reproduced the final unseen-band score and a historical 16-clip result.
- The distributed v4 checkpoint was loaded and used for inference from the repository contents.

See the [final benchmark report](results/cnn_15s_12_cleaned_iterative.md) and [training snapshot comparison](results/cnn_v4_training_cleanup_ab.md) for the real-audio experiments.
