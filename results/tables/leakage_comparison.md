# What a file-level random split does to the scores


| model | group split macro-F1 | naive split macro-F1 |
|---|---|---|
| simple_cnn | 0.950 ± 0.029 | 0.873 |
| resnet18 | 0.981 ± 0.004 | 0.878 |

Recall within each class on the naive test split, by what sits in the naive training set (the class mix differs a lot between these groups, so compare across a row, not down a column):

| model | class | group split (no copies) | clean | same-label copy | other-label copy | both |
|---|---|---|---|---|---|---|
| resnet18 | black_rot | 0.976 |  | 1.0 (n=118) |  | 1.0 (n=3) |
| resnet18 | esca | 0.997 | 0.912 (n=102) |  | 0.0 (n=31) |  |
| resnet18 | healthy | 0.994 | 1.0 (n=167) |  |  |  |
| resnet18 | leaf_blight | 0.986 | 0.917 (n=24) | 1.0 (n=38) | 0.0 (n=12) | 0.889 (n=27) |
| simple_cnn | black_rot | 0.905 |  | 1.0 (n=118) |  | 1.0 (n=3) |
| simple_cnn | esca | 0.981 | 0.902 (n=102) |  | 0.194 (n=31) |  |
| simple_cnn | healthy | 0.992 | 1.0 (n=167) |  |  |  |
| simple_cnn | leaf_blight | 0.942 | 0.917 (n=24) | 0.868 (n=38) | 0.167 (n=12) | 0.741 (n=27) |

- same-label copy: an identical/near-identical image with the same label is in train; this inflates scores (memorisation).
- other-label copy: the same image is in train under another label (conflict groups); this deflates scores because the model learned the opposite answer.
- The overall naive-split macro-F1 mixes both effects, so it can even be lower than the group split.
