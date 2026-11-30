# Dataset summary (GVLiD)

| class | files | distinct files (SHA-256) | duplicate groups | independent groups (no label conflict) | files in conflicting groups | train | val | test |
|---|---|---|---|---|---|---|---|---|
| healthy | 1109 | 1093 | 1091 | 1090 | 1 | 762 | 164 | 164 |
| black_rot | 808 | 99 | 99 | 96 | 24 | 68 | 14 | 14 |
| esca | 888 | 888 | 888 | 707 | 181 | 495 | 106 | 106 |
| leaf_blight | 672 | 331 | 330 | 151 | 366 | 105 | 23 | 23 |
| total | 3477 | 2409 | 2226 | 2044 | 572 | 1430 | 307 | 307 |

Image sizes: 1080x1080 (3477 files); modes: {'RGB': 3477}.
Imbalance (largest/smallest class): 1.65x by files, 11.4x by independent groups.
train/val/test count one representative file per group of the official split (seed 42).
