# Test results on `iid_group_seed42` (mean ± sd over seeds)

| model | checkpoint | seeds | params (M) | GMACs | latency ms (bs1, fp32) | train time (min) | accuracy | macro-F1 | F1 healthy | F1 black_rot | F1 esca | F1 leaf_blight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple_cnn | none (from scratch) | 3 | 1.174 | 0.6467 | 1.093 | 5.5 ± 1.3 | 0.980 ± 0.012 | 0.950 ± 0.029 | 0.996 ± 0.002 | 0.906 ± 0.070 | 0.981 ± 0.014 | 0.917 ± 0.038 |
| mobilenetv3_small | mobilenetv3_small_100.lamb_in1k | 3 | 1.522 | 0.0555 | 5.07 | 2.8 ± 0.5 | 0.983 ± 0.004 | 0.943 ± 0.007 | 0.998 ± 0.002 | 0.881 ± 0.021 | 0.989 ± 0.005 | 0.902 ± 0.012 |
| resnet18 | resnet18.tv_in1k | 3 | 11.179 | 1.8136 | 3.203 | 2.3 ± 0.5 | 0.993 ± 0.003 | 0.981 ± 0.004 | 0.997 ± 0.005 | 0.965 ± 0.001 | 0.998 ± 0.003 | 0.965 ± 0.011 |
| convnext_tiny | convnext_tiny.fb_in1k | 3 | 27.823 | 4.4548 | 6.126 | 2.5 ± 0.7 | 0.989 ± 0.010 | 0.966 ± 0.043 | 0.996 ± 0.002 | 0.916 ± 0.117 | 0.994 ± 0.003 | 0.960 ± 0.051 |

Test set: 307 images (one per duplicate group). Checkpoint selected on validation macro-F1. Per-run 95% bootstrap intervals: `runs_ci.md`.
