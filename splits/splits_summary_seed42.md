# GVLiD splits (seed 42, ratios [0.7, 0.15, 0.15])

## Official group split: `iid_group_seed42.csv`

Unit = duplicate group; one representative file per group is used (`use == True`). `conflict` = groups holding the same image under different labels, kept out of train/val/test.

| files used (1 per group) | train | val | test | conflict |
|---|---|---|---|---|
| healthy | 762 | 164 | 164 | 1 |
| black_rot | 68 | 14 | 14 | 24 |
| esca | 495 | 106 | 106 | 181 |
| leaf_blight | 105 | 23 | 23 | 366 |
| total | 1430 | 307 | 307 | 572 |

All files including copies (copies follow their group):

| all files incl. copies | train | val | test | conflict |
|---|---|---|---|---|
| healthy | 773 | 167 | 168 | 1 |
| black_rot | 561 | 112 | 111 | 24 |
| esca | 495 | 106 | 106 | 181 |
| leaf_blight | 210 | 46 | 50 | 366 |
| total | 2039 | 431 | 435 | 572 |


## Naive comparison split: `iid_naive_seed42.csv`

Stratified random split of all files, as the brief literally describes. Percent of val/test files whose identical copy (`leak_exact`) or duplicate-group member (`leak_group`) is in train; `leak_same_label` = that member has the same label (inflates scores), `leak_other_label` = it has another label (conflict groups; deflates scores):

| split | leak_exact | leak_group | leak_same_label | leak_other_label |
|---|---|---|---|---|
| test | 35.6 | 43.9 | 35.6 | 14.0 |
| val | 37.4 | 43.9 | 37.4 | 11.3 |

By class:

| split | label | leak_exact | leak_group | leak_same_label | leak_other_label |
|---|---|---|---|---|---|
| test | black_rot | 100.0 | 100.0 | 100.0 | 2.5 |
| test | esca | 0.0 | 23.3 | 0.0 | 23.3 |
| test | healthy | 0.0 | 0.0 | 0.0 | 0.0 |
| test | leaf_blight | 64.4 | 76.2 | 64.4 | 38.6 |
| val | black_rot | 100.0 | 100.0 | 100.0 | 0.0 |
| val | esca | 0.8 | 16.5 | 0.0 | 16.5 |
| val | healthy | 2.4 | 3.0 | 3.0 | 0.0 |
| val | leaf_blight | 68.3 | 80.2 | 68.3 | 36.6 |

