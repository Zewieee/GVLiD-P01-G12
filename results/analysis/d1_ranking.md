# D1: which model performs best on `iid_group_seed42`?

| model | macro_f1_mean | macro_f1_sd | accuracy_mean | seeds | mean 95% CI (per-run, averaged) |
|---|---|---|---|---|---|
| resnet18 | 0.981 | 0.004 | 0.993 | 3 | [0.952, 1.000] |
| convnext_tiny | 0.966 | 0.043 | 0.989 | 3 | [0.933, 0.990] |
| simple_cnn | 0.95 | 0.029 | 0.98 | 3 | [0.902, 0.986] |
| mobilenetv3_small | 0.943 | 0.007 | 0.983 | 3 | [0.888, 0.987] |

Paired bootstrap, resnet18 minus convnext_tiny (same test images, resampled within class):

| seed | macro-F1 difference | 95% CI | resolved |
|---|---|---|---|
| 0 | -0.005 | [-0.047, 0.036] | no (interval contains 0) |
| 1 | 0.069 | [0.004, 0.143] | yes |
| 2 | -0.019 | [-0.044, 0.002] | no (interval contains 0) |

