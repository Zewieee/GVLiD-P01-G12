# Independent groups per lighting value

One representative per non-conflict duplicate group, all splits, from `splits/iid_group_seed42.csv` joined with metadata lighting. The lighting field failed the audit's checks.

| lighting (metadata, unverified) | healthy | black_rot | esca | leaf_blight |
|---|---|---|---|---|
| Natural sunlight | 359 | 28 | 240 | 55 |
| Overcast | 349 | 38 | 250 | 45 |
| Partly cloudy | 382 | 30 | 217 | 51 |
| train domain: sunlight + overcast | 708 | 66 | 490 | 100 |
