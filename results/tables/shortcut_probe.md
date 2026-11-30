# Shortcut probe: predicting the class from global image statistics

Logistic regression (standardised, class-balanced) trained on the train split and scored on the test split of the official group split, one file per group. Features are whole-image averages, so they carry no lesion shape. Chance macro-F1 = 0.25.

| features | test macro-F1 | 95% CI | test accuracy |
|---|---|---|---|
| all global statistics | 0.665 | [0.592, 0.739] | 0.785 |
| sharpness only (acquisition) | 0.41 | [0.353, 0.472] | 0.505 |
| brightness only (acquisition) | 0.302 | [0.253, 0.354] | 0.414 |
| colour means and stds only | 0.645 | [0.572, 0.718] | 0.779 |

Caveat: colour statistics also reflect symptoms (red-brown lesions), so colour alone is not pure shortcut evidence; sharpness and brightness are acquisition properties.
