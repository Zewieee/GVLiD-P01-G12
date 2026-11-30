# RQ4: masking plant vs non-plant pixels (mean ± sd over seeds)

| model | F1 clean | p(true) clean | F1 background removed | p(true) background removed | F1 plant removed | p(true) plant removed |
|---|---|---|---|---|---|---|
| simple_cnn | 0.950 ± 0.029 | 0.967 ± 0.016 | 0.589 ± 0.057 | 0.590 ± 0.080 | 0.241 ± 0.095 | 0.314 ± 0.142 |
| mobilenetv3_small | 0.943 ± 0.007 | 0.983 ± 0.004 | 0.795 ± 0.103 | 0.854 ± 0.054 | 0.571 ± 0.033 | 0.783 ± 0.109 |
| resnet18 | 0.981 ± 0.004 | 0.987 ± 0.002 | 0.757 ± 0.029 | 0.814 ± 0.015 | 0.637 ± 0.017 | 0.825 ± 0.044 |
| convnext_tiny | 0.966 ± 0.043 | 0.986 ± 0.009 | 0.872 ± 0.044 | 0.913 ± 0.015 | 0.864 ± 0.036 | 0.922 ± 0.043 |

IID test set, 307 images. p(true) = mean softmax probability of the true class. Removed pixels are set to the ImageNet mean colour. Share of the image covered by the vegetation mask, by class: healthy 0.67, black_rot 0.53, esca 0.55, leaf_blight 0.42. If 'plant removed' keeps a high F1, the non-plant pixels (hand, soil, sky, framing) carry class information.
