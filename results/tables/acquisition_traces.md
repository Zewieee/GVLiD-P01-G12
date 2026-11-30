# Acquisition traces by class (all files)

EXIF camera (Make Model):

| exif_device | healthy | black_rot | esca | leaf_blight |
|---|---|---|---|---|
| Xiaomi M2101K6I | 0 | 96 | 0 | 76 |
| no_exif | 1109 | 32 | 888 | 364 |
| samsung SM-A037F | 0 | 680 | 0 | 232 |

JPEG DPI field:

| dpi | healthy | black_rot | esca | leaf_blight |
|---|---|---|---|---|
| 120x120 | 862 | 16 | 888 | 364 |
| 72x72 | 247 | 792 | 0 | 308 |

Global statistics on a 256 px copy (brightness = mean luma 0-255, saturation 0-1, sharpness = variance of the Laplacian):

| label | brightness mean | brightness std | saturation mean | saturation std | sharpness mean | sharpness std |
|---|---|---|---|---|---|---|
| healthy | 114.33 | 16.94 | 0.6 | 0.08 | 1284.78 | 531.71 |
| black_rot | 134.58 | 17.86 | 0.54 | 0.1 | 477.12 | 212.13 |
| esca | 117.07 | 18.12 | 0.48 | 0.15 | 1079.87 | 599.02 |
| leaf_blight | 122.6 | 18.67 | 0.51 | 0.13 | 856.02 | 572.75 |
