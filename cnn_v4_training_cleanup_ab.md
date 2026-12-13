# v4 CNN comparison before and after training-data cleanup

Both v4 ensembles use the same architectures, seeds, optimizer settings, epoch counts and song-level probability averaging. The historical dataset has 2,000 training audio files with 1,980 unique song IDs. The cleaned dataset has 2,000 training files and 2,000 unique song IDs. The cleaned 500-song test set is the primary benchmark.

## Crossed train/test releases

| Test release | Training release | Same bands | Unseen bands | Overall |
|---|---|---:|---:|---:|
| Cleaned | Pre-cleanup training | 109/150 (72.67%) | 175/350 (50.00%) | 284/500 (56.80%) |
| Cleaned | Cleaned training | 109/150 (72.67%) | 176/350 (50.29%) | 285/500 (57.00%) |
| Pre-cleanup | Pre-cleanup training | 105/150 (70.00%) | 169/350 (48.29%) | 274/500 (54.80%) |
| Pre-cleanup | Cleaned training | 106/150 (70.67%) | 168/350 (48.00%) | 274/500 (54.80%) |

The historical test release includes recordings that were later replaced for label or source problems. Its results describe the old benchmark.

## Per-genre scores on the cleaned test set

| Genre | Pre-cleanup train, same bands | Cleaned train, same bands | Pre-cleanup train, unseen bands | Cleaned train, unseen bands |
|---|---:|---:|---:|---:|
| Black Metal | 11/15 (73.33%) | 10/15 (66.67%) | 18/35 (51.43%) | 19/35 (54.29%) |
| Death Metal | 12/15 (80.00%) | 10/15 (66.67%) | 19/35 (54.29%) | 18/35 (51.43%) |
| Deathcore | 13/15 (86.67%) | 12/15 (80.00%) | 32/35 (91.43%) | 32/35 (91.43%) |
| Groove Metal | 8/15 (53.33%) | 11/15 (73.33%) | 5/35 (14.29%) | 7/35 (20.00%) |
| Hardcore | 10/15 (66.67%) | 12/15 (80.00%) | 7/35 (20.00%) | 8/35 (22.86%) |
| Melodic Death Metal | 11/15 (73.33%) | 13/15 (86.67%) | 11/35 (31.43%) | 11/35 (31.43%) |
| Metalcore | 8/15 (53.33%) | 9/15 (60.00%) | 20/35 (57.14%) | 23/35 (65.71%) |
| Nu Metal | 13/15 (86.67%) | 13/15 (86.67%) | 26/35 (74.29%) | 27/35 (77.14%) |
| Progressive Metal | 14/15 (93.33%) | 13/15 (86.67%) | 24/35 (68.57%) | 22/35 (62.86%) |
| Thrash Metal | 9/15 (60.00%) | 6/15 (40.00%) | 13/35 (37.14%) | 9/35 (25.71%) |

## Same 457 recordings, using cleaned test clips

| Group | Pre-cleanup training | Cleaned training |
|---|---:|---:|
| Same bands | 101/142 (71.13%) | 101/142 (71.13%) |
| Unseen bands | 157/315 (49.84%) | 157/315 (49.84%) |
| Overall | 258/457 (56.46%) | 258/457 (56.46%) |
