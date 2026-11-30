# Leakage of a file-level random split (comparison only)

| naive test split | % identical file in train | % any group member in train | % same-label copy in train | % other-label copy in train |
|---|---|---|---|---|
| healthy | 0.0 | 0.0 | 0.0 | 0.0 |
| black_rot | 100.0 | 100.0 | 100.0 | 2.5 |
| esca | 0.0 | 23.3 | 0.0 | 23.3 |
| leaf_blight | 64.4 | 76.2 | 64.4 | 38.6 |
| all test files | 35.6 | 43.9 | 35.6 | 14.0 |

A same-label copy in train inflates scores (memorisation); an other-label copy (the conflict groups) deflates them. The official split groups duplicates, so all of this is 0 there by construction.
