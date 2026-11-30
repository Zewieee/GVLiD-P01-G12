# Protocol check of the runs

| split | model | seed | pretrained | image_size | epochs (max/run) | best epoch | device | timm | git |
|---|---|---|---|---|---|---|---|---|---|
| iid_group_seed42 | convnext_tiny | 0 | True | 224 | 30/15 | 8 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | convnext_tiny | 1 | True | 224 | 30/12 | 5 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | convnext_tiny | 2 | True | 224 | 30/21 | 14 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | mobilenetv3_small | 0 | True | 224 | 30/23 | 16 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | mobilenetv3_small | 1 | True | 224 | 30/25 | 18 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | mobilenetv3_small | 2 | True | 224 | 30/17 | 10 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | resnet18 | 0 | True | 224 | 30/23 | 16 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | resnet18 | 1 | True | 224 | 30/17 | 10 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | resnet18 | 2 | True | 224 | 30/16 | 9 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | simple_cnn | 0 | False | 224 | 60/34 | 22 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | simple_cnn | 1 | False | 224 | 60/49 | 37 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_group_seed42 | simple_cnn | 2 | False | 224 | 60/54 | 42 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_naive_seed42 | resnet18 | 0 | True | 224 | 30/30 | 26 | Tesla T4 | 1.0.30 | zip-6c21214a69 |
| iid_naive_seed42 | simple_cnn | 0 | False | 224 | 60/60 | 55 | Tesla T4 | 1.0.30 | zip-6c21214a69 |

All runs follow the protocol.
