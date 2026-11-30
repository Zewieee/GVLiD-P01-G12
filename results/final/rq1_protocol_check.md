# RQ1 protocol check


| split | model | seed | pretrained | device | epochs (max/run) | best epoch | same config as IID |
|---|---|---|---|---|---|---|---|
| iid_sizematched_vineyard_seed42 | convnext_tiny | 0 | True | Tesla T4 | 30/20 | 13 | True |
| iid_sizematched_vineyard_seed42 | convnext_tiny | 1 | True | Tesla T4 | 30/19 | 12 | True |
| iid_sizematched_vineyard_seed42 | convnext_tiny | 2 | True | Tesla T4 | 30/14 | 7 | True |
| iid_sizematched_vineyard_seed42 | mobilenetv3_small | 0 | True | Tesla T4 | 30/30 | 24 | True |
| iid_sizematched_vineyard_seed42 | mobilenetv3_small | 1 | True | Tesla T4 | 30/30 | 24 | True |
| iid_sizematched_vineyard_seed42 | mobilenetv3_small | 2 | True | Tesla T4 | 30/26 | 19 | True |
| iid_sizematched_vineyard_seed42 | resnet18 | 0 | True | Tesla T4 | 30/22 | 15 | True |
| iid_sizematched_vineyard_seed42 | resnet18 | 1 | True | Tesla T4 | 30/16 | 9 | True |
| iid_sizematched_vineyard_seed42 | resnet18 | 2 | True | Tesla T4 | 30/11 | 4 | True |
| iid_sizematched_vineyard_seed42 | simple_cnn | 0 | False | Tesla T4 | 60/56 | 44 | True |
| iid_sizematched_vineyard_seed42 | simple_cnn | 1 | False | Tesla T4 | 60/21 | 9 | True |
| iid_sizematched_vineyard_seed42 | simple_cnn | 2 | False | Tesla T4 | 60/51 | 39 | True |
| iid_group_seed42 | convnext_tiny | 0 | True | Tesla T4 | 30/15 | 8 | True |
| iid_group_seed42 | convnext_tiny | 1 | True | Tesla T4 | 30/12 | 5 | True |
| iid_group_seed42 | convnext_tiny | 2 | True | Tesla T4 | 30/21 | 14 | True |
| iid_group_seed42 | mobilenetv3_small | 0 | True | Tesla T4 | 30/23 | 16 | True |
| iid_group_seed42 | mobilenetv3_small | 1 | True | Tesla T4 | 30/25 | 18 | True |
| iid_group_seed42 | mobilenetv3_small | 2 | True | Tesla T4 | 30/17 | 10 | True |
| iid_group_seed42 | resnet18 | 0 | True | Tesla T4 | 30/23 | 16 | True |
| iid_group_seed42 | resnet18 | 1 | True | Tesla T4 | 30/17 | 10 | True |
| iid_group_seed42 | resnet18 | 2 | True | Tesla T4 | 30/16 | 9 | True |
| iid_group_seed42 | simple_cnn | 0 | False | Tesla T4 | 60/34 | 22 | True |
| iid_group_seed42 | simple_cnn | 1 | False | Tesla T4 | 60/49 | 37 | True |
| iid_group_seed42 | simple_cnn | 2 | False | Tesla T4 | 60/54 | 42 | True |
| ood_vineyard_seed42 | convnext_tiny | 0 | True | Tesla T4 | 30/16 | 9 | True |
| ood_vineyard_seed42 | convnext_tiny | 1 | True | Tesla T4 | 30/12 | 5 | True |
| ood_vineyard_seed42 | convnext_tiny | 2 | True | Tesla T4 | 30/12 | 5 | True |
| ood_vineyard_seed42 | mobilenetv3_small | 0 | True | Tesla T4 | 30/29 | 22 | True |
| ood_vineyard_seed42 | mobilenetv3_small | 1 | True | Tesla T4 | 30/16 | 9 | True |
| ood_vineyard_seed42 | mobilenetv3_small | 2 | True | Tesla T4 | 30/28 | 21 | True |
| ood_vineyard_seed42 | resnet18 | 0 | True | Tesla T4 | 30/13 | 6 | True |
| ood_vineyard_seed42 | resnet18 | 1 | True | Tesla T4 | 30/17 | 10 | True |
| ood_vineyard_seed42 | resnet18 | 2 | True | Tesla T4 | 30/19 | 12 | True |
| ood_vineyard_seed42 | simple_cnn | 0 | False | Tesla T4 | 60/47 | 35 | True |
| ood_vineyard_seed42 | simple_cnn | 1 | False | Tesla T4 | 60/59 | 47 | True |
| ood_vineyard_seed42 | simple_cnn | 2 | False | Tesla T4 | 60/47 | 35 | True |

Seeds per model and protocol:

| model | control | iid | ood |
|---|---|---|---|
| convnext_tiny | 3 | 3 | 3 |
| mobilenetv3_small | 3 | 3 | 3 |
| resnet18 | 3 | 3 | 3 |
| simple_cnn | 3 | 3 | 3 |

## Warnings

- none
