# Confusion counts on the test set (`iid_group_seed42`, seeds 0-2 summed)

Rows = true class, columns = predicted class. From `results/predictions/iid_group_seed42/*_test.csv`.


## ResNet-18

| true \ predicted | healthy | black rot | esca | leaf blight |
|---|---|---|---|---|
| healthy | 489 | 1 | 0 | 2 |
| black rot | 0 | 41 | 0 | 1 |
| esca | 0 | 0 | 317 | 1 |
| leaf blight | 0 | 1 | 0 | 68 |

## ConvNeXt-Tiny

| true \ predicted | healthy | black rot | esca | leaf blight |
|---|---|---|---|---|
| healthy | 490 | 0 | 2 | 0 |
| black rot | 0 | 37 | 0 | 5 |
| esca | 2 | 0 | 316 | 0 |
| leaf blight | 0 | 1 | 0 | 68 |

## Simple CNN

| true \ predicted | healthy | black rot | esca | leaf blight |
|---|---|---|---|---|
| healthy | 488 | 0 | 4 | 0 |
| black rot | 0 | 38 | 0 | 4 |
| esca | 0 | 2 | 312 | 4 |
| leaf blight | 0 | 2 | 2 | 65 |

## MobileNetV3-Small

| true \ predicted | healthy | black rot | esca | leaf blight |
|---|---|---|---|---|
| healthy | 492 | 0 | 0 | 0 |
| black rot | 0 | 37 | 1 | 4 |
| esca | 2 | 0 | 316 | 0 |
| leaf blight | 0 | 5 | 4 | 60 |
