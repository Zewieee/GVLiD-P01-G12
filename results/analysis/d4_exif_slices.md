# D4 (a): recall by EXIF camera within classes that have more than one camera group

| model | class | EXIF camera | n | recall |
|---|---|---|---|---|
| simple_cnn | black_rot | Xiaomi M2101K6I | 1 | 1.0 |
| simple_cnn | black_rot | samsung SM-A037F | 13 | 0.846 |
| simple_cnn | leaf_blight | Xiaomi M2101K6I | 7 | 1.0 |
| simple_cnn | leaf_blight | samsung SM-A037F | 16 | 0.938 |
| mobilenetv3_small | black_rot | Xiaomi M2101K6I | 1 | 1.0 |
| mobilenetv3_small | black_rot | samsung SM-A037F | 13 | 0.923 |
| mobilenetv3_small | leaf_blight | Xiaomi M2101K6I | 7 | 1.0 |
| mobilenetv3_small | leaf_blight | samsung SM-A037F | 16 | 0.812 |
| resnet18 | black_rot | Xiaomi M2101K6I | 1 | 1.0 |
| resnet18 | black_rot | samsung SM-A037F | 13 | 0.923 |
| resnet18 | leaf_blight | Xiaomi M2101K6I | 7 | 1.0 |
| resnet18 | leaf_blight | samsung SM-A037F | 16 | 1.0 |
| convnext_tiny | black_rot | Xiaomi M2101K6I | 1 | 1.0 |
| convnext_tiny | black_rot | samsung SM-A037F | 13 | 1.0 |
| convnext_tiny | leaf_blight | Xiaomi M2101K6I | 7 | 1.0 |
| convnext_tiny | leaf_blight | samsung SM-A037F | 16 | 0.938 |

Only black rot and leaf blight files carry phone EXIF, so compare within those classes; small groups make single differences noisy.
