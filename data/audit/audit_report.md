# GVLiD data audit

Generated 2026-10-23T03:13:51+00:00 from `C:\Users\gamin\AppData\Roaming\Claude\scratch-workspaces\d382a266-6e3f-4cab-92ef-769827af1082\a678fa02-94c6-4f1c-b075-8388412f9318\scratch-2026-10-23-1be954\data\mendeley\DATASET`.

## Warnings

- 1068 of 3477 files (30.7%) are byte-identical copies of another file. A file-level random split will leak copies into the test set.
- 182 duplicate groups (572 files) contain the same image under different labels: {'black_rot|leaf_blight': 1, 'black_rot|esca': 2, 'esca|healthy': 1, 'esca|leaf_blight': 178}.
- Sorted folder order ['Black rot', 'esca', 'healthy', 'leaf blight'] gives classes ['black_rot', 'esca', 'healthy', 'leaf_blight'], not the brief's order ['healthy', 'black_rot', 'esca', 'leaf_blight']; never use torchvision ImageFolder's class_to_idx.
- Files with non-standard names: ['Black rot/mega dataset (31) - Copy - Copy - Copy.jpg']
- Camera EXIF survives only in some files ({'black_rot': 776, 'leaf_blight': 308}); devices seen: ['Xiaomi M2101K6I', 'samsung SM-A037F']. Class-correlated acquisition traces are a shortcut risk.
- metadata meta.Disease_Type disagrees with the folder label for 1344 files; never use it as a label.
- metadata meta.Plant_Health_Status (healthy vs diseased) disagrees with the folder label for 1342 files.
- metadata fields with one value for every file: {'meta.Device_Specifications.Device_Name': 'Redmi Note 10 5G', 'meta.Device_Specifications.Sensor': 'Sony IMX 582 1/2rr', 'meta.Device_Specifications.OS': 'Android'}.
- metadata field meta.Environmental_Conditions.Time_of_Capture: every timestamp falls on one date (2023-06-15T07:30:00+05:30 to 2023-06-15T20:00:00+05:30).

## Files and independent groups per class

A *group* joins byte-identical files and near-identical images (pHash Hamming distance <= 6). Groups, not files, are the unit for splitting.

| label | files | distinct_files_sha256 | groups_total | groups_without_conflict | files_in_conflict_groups |
|---|---|---|---|---|---|
| healthy | 1109 | 1093 | 1091 | 1090 | 1 |
| black_rot | 808 | 99 | 99 | 96 | 24 |
| esca | 888 | 888 | 888 | 707 | 181 |
| leaf_blight | 672 | 331 | 330 | 151 | 366 |
| total | 3477 | 2409 | 2226 | 2044 | 572 |

## Duplicates

- Distinct files (SHA-256): 2409 of 3477; redundant copies: 1068
- Exact-duplicate groups: 446 (1514 files)
- Near-duplicate pairs among distinct files: 183 (180 across classes)
- Group size distribution (size: count): {1: 1779, 2: 168, 3: 174, 4: 2, 5: 4, 7: 1, 8: 92, 9: 3, 10: 1, 16: 2}
- Conflicting-label groups: 182 {'black_rot|leaf_blight': 1, 'black_rot|esca': 2, 'esca|healthy': 1, 'esca|leaf_blight': 178}

## Acquisition traces by class

EXIF camera:

| exif_device | healthy | black_rot | esca | leaf_blight |
|---|---|---|---|---|
| Xiaomi M2101K6I | 0 | 96 | 0 | 76 |
| no_exif | 1109 | 32 | 888 | 364 |
| samsung SM-A037F | 0 | 680 | 0 | 232 |

DPI field:

| dpi | healthy | black_rot | esca | leaf_blight |
|---|---|---|---|---|
| 120x120 | 862 | 16 | 888 | 364 |
| 72x72 | 247 | 792 | 0 | 308 |

Global image statistics (256 px copy):

| label | brightness_mean | brightness_std | saturation_mean | saturation_std | sharpness_mean | sharpness_std |
|---|---|---|---|---|---|---|
| healthy | 114.332 | 16.942 | 0.596 | 0.083 | 1284.78 | 531.712 |
| black_rot | 134.584 | 17.861 | 0.541 | 0.101 | 477.12 | 212.126 |
| esca | 117.067 | 18.116 | 0.479 | 0.15 | 1079.87 | 599.015 |
| leaf_blight | 122.595 | 18.672 | 0.515 | 0.127 | 856.021 | 572.746 |

## Metadata checks

Source `C:\Users\gamin\AppData\Roaming\Claude\scratch-workspaces\d382a266-6e3f-4cab-92ef-769827af1082\a678fa02-94c6-4f1c-b075-8388412f9318\scratch-2026-10-23-1be954\data\mendeley\DATASET\metadata.json`: 3477 records, matched 3477 files.

| field | distinct values | Cramér's V with class | most common |
|---|---|---|---|
| meta.Image_ID | 3477 |  | IMG_0001 (1), IMG_0002 (1), IMG_0003 (1) |
| meta.image_filename | 3477 |  | black rot001.jpg (1), black rot002.jpg (1), black rot003.jpg (1) |
| meta.Location.Vineyard | 28 | 0.095 | Vineyard_24 (144), Vineyard_26 (142), Vineyard_23 (135) |
| meta.Location.GPS.Latitude | 28 | 0.095 | 18.80256 (144), 18.772686 (142), 18.802795 (135) |
| meta.Location.GPS.Longitude | 28 | 0.095 | 73.971838 (144), 74.01904 (142), 74.069959 (135) |
| meta.Environmental_Conditions.Time_of_Capture | 540 |  | 2023-06-15T13:50:00+05:30 (18), 2023-06-15T14:51:00+05:30 (17), 2023-06-15T17:20:00+05:30 (15) |
| meta.Environmental_Conditions.Lighting | 3 | 0.029 | Natural sunlight (1175), Overcast (1164), Partly cloudy (1138) |
| meta.Environmental_Conditions.Weather | 3 | 0.026 | Windy (1176), Humid (1160), Clear (1141) |
| meta.Plant_Health_Status | 2 | 0.805 | Diseased (2368), Healthy (1109) |
| meta.Disease_Type | 4 |  | Healthy (1109), Esca (888), Black Rot (809) |
| meta.Device_Specifications.Device_Name | 1 |  | Redmi Note 10 5G (3477) |
| meta.Device_Specifications.Sensor | 1 |  | Sony IMX 582 1/2rr (3477) |
| meta.Device_Specifications.OS | 1 |  | Android (3477) |

## Files

- `manifest.csv`: one row per image
- `duplicate_groups.csv`: groups with more than one file
- `audit_summary.json`: numbers above, machine-readable
