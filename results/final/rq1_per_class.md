# RQ1: per-class F1 change (ΔF1 = IID - OOD, mean ± sd over seeds)

| model | class | F1_IID | F1_OOD | ΔF1 |
|---|---|---|---|---|
| simple_cnn | healthy | 0.996 ± 0.002 | 0.994 ± 0.005 | 0.002 ± 0.005 |
| simple_cnn | black_rot | 0.906 ± 0.070 | 0.880 ± 0.011 | 0.026 ± 0.080 |
| simple_cnn | esca | 0.981 ± 0.014 | 0.986 ± 0.009 | -0.005 ± 0.023 |
| simple_cnn | leaf_blight | 0.917 ± 0.038 | 0.928 ± 0.015 | -0.012 ± 0.032 |
| mobilenetv3_small | healthy | 0.998 ± 0.002 | 0.997 ± 0.003 | 0.001 ± 0.001 |
| mobilenetv3_small | black_rot | 0.881 ± 0.021 | 0.880 ± 0.021 | 0.001 ± 0.003 |
| mobilenetv3_small | esca | 0.989 ± 0.005 | 0.993 ± 0.007 | -0.004 ± 0.002 |
| mobilenetv3_small | leaf_blight | 0.902 ± 0.012 | 0.912 ± 0.023 | -0.010 ± 0.012 |
| resnet18 | healthy | 0.997 ± 0.005 | 0.992 ± 0.007 | 0.005 ± 0.010 |
| resnet18 | black_rot | 0.965 ± 0.001 | 0.921 ± 0.071 | 0.044 ± 0.069 |
| resnet18 | esca | 0.998 ± 0.003 | 0.990 ± 0.006 | 0.008 ± 0.004 |
| resnet18 | leaf_blight | 0.965 ± 0.011 | 0.936 ± 0.050 | 0.029 ± 0.044 |
| convnext_tiny | healthy | 0.996 ± 0.002 | 0.995 ± 0.001 | 0.001 ± 0.003 |
| convnext_tiny | black_rot | 0.916 ± 0.117 | 0.915 ± 0.039 | 0.001 ± 0.117 |
| convnext_tiny | esca | 0.994 ± 0.003 | 0.994 ± 0.003 | -0.000 ± 0.006 |
| convnext_tiny | leaf_blight | 0.960 ± 0.051 | 0.942 ± 0.030 | 0.018 ± 0.065 |

IID test per class: healthy 164, black_rot 14, esca 106, leaf_blight 23; OOD test per class: healthy 263, black_rot 24, esca 203, leaf_blight 36.
