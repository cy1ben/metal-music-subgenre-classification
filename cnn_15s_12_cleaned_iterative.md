# Iterative CNN optimization on the cleaned 12-clip dataset

All model selection used five artist-disjoint folds of the 2,000-song training set. The selected recipes were refitted on all 2,000 songs before evaluation on the same 500 cleaned test songs.

## Validation search

The reproduced baseline macro recall was 51.90%. The selected macro recall was 57.00%. The search stopped after two consecutive rounds below a 0.50 percentage-point gain.

| Round | New recipes | Best validation macro recall | Gain (percentage points) |
|---:|---|---:|---:|
| 1 | multiscale, temporal_context | 54.60% | 2.70 |
| 2 | temporal_context_song | 55.55% | 0.95 |
| 3 | temporal_context_seed197 | 56.10% | 0.55 |
| 4 | temporal_context_seed239 | 56.70% | 0.60 |
| 5 | temporal_context_seed283 | 56.90% | 0.20 |
| 6 | temporal_context_seed239_seed331 | 57.00% | 0.10 |

Selected CNN members

- temporal_context (spectral_temporal, seed 131, 5 clip epochs).
- temporal_context_seed239 (spectral_temporal, seed 239, 8 clip epochs).
- temporal_context_seed239_seed331 (spectral_temporal, seed 331, 7 clip epochs).

## Song accuracy on the same 500 cleaned test songs

| Model | Same bands | Unseen bands | Overall |
|---|---:|---:|---:|
| KNN | 86/150 (57.33%) | 119/350 (34.00%) | 205/500 (41.00%) |
| RBF SVM | 90/150 (60.00%) | 132/350 (37.71%) | 222/500 (44.40%) |
| Random Forest | 86/150 (57.33%) | 137/350 (39.14%) | 223/500 (44.60%) |
| Cleaned CNN (4 epochs) | 96/150 (64.00%) | 144/350 (41.14%) | 240/500 (48.00%) |
| Previous CNN ensemble | 107/150 (71.33%) | 150/350 (42.86%) | 257/500 (51.40%) |
| Iterative CNN | 109/150 (72.67%) | 176/350 (50.29%) | 285/500 (57.00%) |

## Accuracy by genre

### Same bands

| Genre | KNN | RBF SVM | Random Forest | Cleaned CNN (4 epochs) | Previous CNN ensemble | Iterative CNN |
|---|---:|---:|---:|---:|---:|---:|
| Black Metal | 4/15 (26.67%) | 9/15 (60.00%) | 11/15 (73.33%) | 8/15 (53.33%) | 9/15 (60.00%) | 10/15 (66.67%) |
| Death Metal | 9/15 (60.00%) | 10/15 (66.67%) | 9/15 (60.00%) | 9/15 (60.00%) | 9/15 (60.00%) | 10/15 (66.67%) |
| Deathcore | 10/15 (66.67%) | 11/15 (73.33%) | 11/15 (73.33%) | 12/15 (80.00%) | 11/15 (73.33%) | 12/15 (80.00%) |
| Groove Metal | 8/15 (53.33%) | 6/15 (40.00%) | 6/15 (40.00%) | 10/15 (66.67%) | 11/15 (73.33%) | 11/15 (73.33%) |
| Hardcore | 8/15 (53.33%) | 8/15 (53.33%) | 7/15 (46.67%) | 7/15 (46.67%) | 10/15 (66.67%) | 12/15 (80.00%) |
| Melodic Death Metal | 11/15 (73.33%) | 10/15 (66.67%) | 9/15 (60.00%) | 8/15 (53.33%) | 12/15 (80.00%) | 13/15 (86.67%) |
| Metalcore | 6/15 (40.00%) | 5/15 (33.33%) | 3/15 (20.00%) | 8/15 (53.33%) | 10/15 (66.67%) | 9/15 (60.00%) |
| Nu Metal | 13/15 (86.67%) | 11/15 (73.33%) | 11/15 (73.33%) | 11/15 (73.33%) | 12/15 (80.00%) | 13/15 (86.67%) |
| Progressive Metal | 12/15 (80.00%) | 13/15 (86.67%) | 13/15 (86.67%) | 13/15 (86.67%) | 15/15 (100.00%) | 13/15 (86.67%) |
| Thrash Metal | 5/15 (33.33%) | 7/15 (46.67%) | 6/15 (40.00%) | 10/15 (66.67%) | 8/15 (53.33%) | 6/15 (40.00%) |

### Unseen bands

| Genre | KNN | RBF SVM | Random Forest | Cleaned CNN (4 epochs) | Previous CNN ensemble | Iterative CNN |
|---|---:|---:|---:|---:|---:|---:|
| Black Metal | 2/35 (5.71%) | 13/35 (37.14%) | 15/35 (42.86%) | 17/35 (48.57%) | 18/35 (51.43%) | 19/35 (54.29%) |
| Death Metal | 9/35 (25.71%) | 10/35 (28.57%) | 12/35 (34.29%) | 7/35 (20.00%) | 12/35 (34.29%) | 18/35 (51.43%) |
| Deathcore | 29/35 (82.86%) | 32/35 (91.43%) | 31/35 (88.57%) | 31/35 (88.57%) | 30/35 (85.71%) | 32/35 (91.43%) |
| Groove Metal | 10/35 (28.57%) | 3/35 (8.57%) | 3/35 (8.57%) | 9/35 (25.71%) | 4/35 (11.43%) | 7/35 (20.00%) |
| Hardcore | 3/35 (8.57%) | 5/35 (14.29%) | 2/35 (5.71%) | 7/35 (20.00%) | 6/35 (17.14%) | 8/35 (22.86%) |
| Melodic Death Metal | 13/35 (37.14%) | 13/35 (37.14%) | 15/35 (42.86%) | 2/35 (5.71%) | 9/35 (25.71%) | 11/35 (31.43%) |
| Metalcore | 9/35 (25.71%) | 9/35 (25.71%) | 6/35 (17.14%) | 11/35 (31.43%) | 18/35 (51.43%) | 23/35 (65.71%) |
| Nu Metal | 18/35 (51.43%) | 14/35 (40.00%) | 21/35 (60.00%) | 16/35 (45.71%) | 15/35 (42.86%) | 27/35 (77.14%) |
| Progressive Metal | 17/35 (48.57%) | 24/35 (68.57%) | 24/35 (68.57%) | 24/35 (68.57%) | 23/35 (65.71%) | 22/35 (62.86%) |
| Thrash Metal | 9/35 (25.71%) | 9/35 (25.71%) | 8/35 (22.86%) | 20/35 (57.14%) | 15/35 (42.86%) | 9/35 (25.71%) |

## Comparison on the 457 shared recordings

| Group | Pre-cleanup CNN | Previous CNN ensemble | Iterative CNN |
|---|---:|---:|---:|
| Same bands | 90/142 (63.38%) | 99/142 (69.72%) | 101/142 (71.13%) |
| Unseen bands | 136/315 (43.17%) | 136/315 (43.17%) | 157/315 (49.84%) |
| Overall | 226/457 (49.45%) | 235/457 (51.42%) | 258/457 (56.46%) |
