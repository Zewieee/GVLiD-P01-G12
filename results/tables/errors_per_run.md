# Test errors per run (`iid_group_seed42`)

Counted from `results/predictions/iid_group_seed42/*_test.csv`.

| model | seed | test images | errors | black_rot correct | leaf_blight correct |
|---|---|---|---|---|---|
| convnext_tiny | 0 | 307 | 2 | 14/14 | 22/23 |
| convnext_tiny | 1 | 307 | 7 | 9/14 | 23/23 |
| convnext_tiny | 2 | 307 | 1 | 14/14 | 23/23 |
| mobilenetv3_small | 0 | 307 | 4 | 13/14 | 20/23 |
| mobilenetv3_small | 1 | 307 | 6 | 12/14 | 20/23 |
| mobilenetv3_small | 2 | 307 | 6 | 12/14 | 20/23 |
| resnet18 | 0 | 307 | 2 | 13/14 | 23/23 |
| resnet18 | 1 | 307 | 1 | 14/14 | 22/23 |
| resnet18 | 2 | 307 | 3 | 14/14 | 23/23 |
| simple_cnn | 0 | 307 | 10 | 12/14 | 22/23 |
| simple_cnn | 1 | 307 | 5 | 13/14 | 21/23 |
| simple_cnn | 2 | 307 | 3 | 13/14 | 22/23 |
