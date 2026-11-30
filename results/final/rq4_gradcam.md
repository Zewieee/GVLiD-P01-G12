# RQ4: share of Grad-CAM inside the vegetation mask (true class, mean over seeds)

| model | class | cam_in_plant | plant_area | ratio |
|---|---|---|---|---|
| simple_cnn | black_rot | 0.647 | 0.532 | 1.216 |
| simple_cnn | esca | 0.546 | 0.555 | 0.984 |
| simple_cnn | healthy | 0.696 | 0.669 | 1.039 |
| simple_cnn | leaf_blight | 0.524 | 0.418 | 1.253 |
| mobilenetv3_small | black_rot | 0.671 | 0.532 | 1.262 |
| mobilenetv3_small | esca | 0.505 | 0.555 | 0.91 |
| mobilenetv3_small | healthy | 0.691 | 0.669 | 1.033 |
| mobilenetv3_small | leaf_blight | 0.512 | 0.418 | 1.225 |
| resnet18 | black_rot | 0.662 | 0.532 | 1.244 |
| resnet18 | esca | 0.552 | 0.555 | 0.994 |
| resnet18 | healthy | 0.689 | 0.669 | 1.029 |
| resnet18 | leaf_blight | 0.532 | 0.418 | 1.273 |
| convnext_tiny | black_rot | 0.629 | 0.532 | 1.181 |
| convnext_tiny | esca | 0.538 | 0.555 | 0.969 |
| convnext_tiny | healthy | 0.601 | 0.669 | 0.898 |
| convnext_tiny | leaf_blight | 0.517 | 0.418 | 1.238 |

ratio = share of CAM inside the mask / share of the image covered by the mask; 1 means the CAM is spread like the mask area, above 1 means it concentrates on plant pixels.
