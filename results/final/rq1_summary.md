# RQ1: macro-F1 under IID and OOD evaluation (mean ± sd over seeds)

| model | seeds | F1_IID | F1_OOD | ΔF1 (IID - OOD) | ΔF1 95% CI | F1_IID size-matched | ΔF1 size-matched (control - OOD) |
|---|---|---|---|---|---|---|---|
| simple_cnn | 3 | 0.950 ± 0.029 | 0.947 ± 0.003 | 0.003 ± 0.028 | [-0.028, +0.034] | 0.920 ± 0.044 | -0.027 ± 0.046 |
| mobilenetv3_small | 3 | 0.943 ± 0.007 | 0.945 ± 0.010 | -0.003 ± 0.004 | [-0.041, +0.033] | 0.962 ± 0.015 | 0.016 ± 0.005 |
| resnet18 | 3 | 0.981 ± 0.004 | 0.960 ± 0.033 | 0.021 ± 0.031 | [-0.002, +0.046] | 0.935 ± 0.012 | -0.025 ± 0.044 |
| convnext_tiny | 3 | 0.966 ± 0.043 | 0.962 ± 0.017 | 0.005 ± 0.047 | [-0.025, +0.032] | 0.957 ± 0.021 | -0.005 ± 0.038 |

IID test: `iid_group_seed42`, 307 images. OOD test: `ood_vineyard_seed42`, 526 images. ΔF1 is computed per seed (same seed under both protocols) and then averaged. The 95% interval resamples each test set independently within each class (2000 replicates); an interval that contains 0 means the data cannot tell the two protocols apart for that model. The size-matched column trains on as many IID images as the OOD training set, so it separates the domain shift from the smaller training set.
