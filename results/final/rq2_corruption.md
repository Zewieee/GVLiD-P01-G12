# RQ2: relative macro-F1 drop under corruption (mean ± sd over seeds)

| model | clean macro-F1 | brightness_contrast s1 | brightness_contrast s2 | brightness_contrast s3 | gaussian_blur s1 | gaussian_blur s2 | gaussian_blur s3 | jpeg s1 | jpeg s2 | jpeg s3 |
|---|---|---|---|---|---|---|---|---|---|---|
| simple_cnn | 0.950 ± 0.029 | -0.002 ± 0.009 | 0.294 ± 0.124 | 0.765 ± 0.011 | 0.021 ± 0.025 | 0.159 ± 0.051 | 0.477 ± 0.072 | 0.029 ± 0.030 | 0.080 ± 0.042 | 0.257 ± 0.065 |
| mobilenetv3_small | 0.943 ± 0.007 | 0.025 ± 0.023 | 0.286 ± 0.238 | 0.840 ± 0.108 | 0.033 ± 0.036 | 0.173 ± 0.105 | 0.428 ± 0.143 | 0.015 ± 0.012 | 0.061 ± 0.046 | 0.182 ± 0.106 |
| resnet18 | 0.981 ± 0.004 | 0.018 ± 0.004 | 0.098 ± 0.016 | 0.602 ± 0.092 | 0.056 ± 0.044 | 0.217 ± 0.105 | 0.525 ± 0.093 | 0.036 ± 0.016 | 0.109 ± 0.043 | 0.304 ± 0.105 |
| convnext_tiny | 0.966 ± 0.043 | -0.006 ± 0.025 | 0.014 ± 0.069 | 0.175 ± 0.126 | 0.005 ± 0.079 | 0.099 ± 0.132 | 0.197 ± 0.146 | -0.011 ± 0.040 | 0.031 ± 0.069 | 0.310 ± 0.195 |

Relative drop = (F1_clean - F1_corrupt) / F1_clean on the IID test set (307 images). Severity levels 1 / 2 / 3: brightness_contrast: 0.8, 0.6, 0.4; gaussian_blur: 1, 2, 4; jpeg: 30, 15, 5 (brightness/contrast factor, blur radius in px at 256 px, JPEG quality).
