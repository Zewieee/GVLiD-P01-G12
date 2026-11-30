# D4 (c): class predicted from whole-image statistics only (no lesion shape)

| features | test macro-F1 | accuracy |
|---|---|---|
| all global statistics | 0.665 [0.589, 0.741] | 0.785 |
| sharpness only | 0.410 [0.353, 0.474] | 0.505 |
| brightness only | 0.302 [0.254, 0.355] | 0.414 |

Logistic regression on the official train split, scored on test. Colour partly reflects symptoms; sharpness and brightness are acquisition properties.
