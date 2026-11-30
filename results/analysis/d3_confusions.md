# D3: most frequent confusions (row-normalised rate averaged over models)


| true | predicted | mean_rate | total_count | models |
|---|---|---|---|---|
| black_rot | leaf_blight | 0.083 | 14 | 4 |
| leaf_blight | black_rot | 0.033 | 9 | 4 |
| leaf_blight | esca | 0.022 | 6 | 2 |
| black_rot | esca | 0.006 | 1 | 1 |
| esca | leaf_blight | 0.004 | 5 | 2 |

- Gallery: `errors_black_rot_as_leaf_blight.png` (2 images, most models wrong first).
- Gallery: `errors_leaf_blight_as_black_rot.png` (3 images, most models wrong first).
- Gallery: `errors_leaf_blight_as_esca.png` (1 images, most models wrong first).

## Conflict set (same image filed under two labels; never used for training or test)

| model | labels in group | groups | pred healthy | pred black_rot | pred esca | pred leaf_blight |
|---|---|---|---|---|---|---|
| simple_cnn | black_rot|esca | 2 | 0 | 0 | 2 | 0 |
| simple_cnn | black_rot|leaf_blight | 1 | 0 | 1 | 0 | 0 |
| simple_cnn | esca|healthy | 1 | 0 | 0 | 1 | 0 |
| simple_cnn | esca|leaf_blight | 178 | 0 | 2 | 171 | 5 |
| mobilenetv3_small | black_rot|esca | 2 | 0 | 0 | 2 | 0 |
| mobilenetv3_small | black_rot|leaf_blight | 1 | 0 | 1 | 0 | 0 |
| mobilenetv3_small | esca|healthy | 1 | 0 | 0 | 1 | 0 |
| mobilenetv3_small | esca|leaf_blight | 178 | 0 | 0 | 178 | 0 |
| resnet18 | black_rot|esca | 2 | 0 | 0 | 2 | 0 |
| resnet18 | black_rot|leaf_blight | 1 | 0 | 1 | 0 | 0 |
| resnet18 | esca|healthy | 1 | 0 | 0 | 1 | 0 |
| resnet18 | esca|leaf_blight | 178 | 0 | 0 | 176 | 2 |
| convnext_tiny | black_rot|esca | 2 | 0 | 0 | 2 | 0 |
| convnext_tiny | black_rot|leaf_blight | 1 | 0 | 1 | 0 | 0 |
| convnext_tiny | esca|healthy | 1 | 0 | 0 | 1 | 0 |
| convnext_tiny | esca|leaf_blight | 178 | 1 | 0 | 177 | 0 |

How the models split these images between the two folder labels shows how ambiguous the pair is in the data itself.
