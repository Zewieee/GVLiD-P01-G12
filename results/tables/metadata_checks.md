# Metadata (metadata.json) sanity checks

| field | non-null | distinct values | Cramér's V with class |
|---|---|---|---|
| Image_ID | 3477 | 3477 |  |
| image_filename | 3477 | 3477 |  |
| Location.Vineyard | 3477 | 28 | 0.095 |
| Location.GPS.Latitude | 3477 | 28 | 0.095 |
| Location.GPS.Longitude | 3477 | 28 | 0.095 |
| Environmental_Conditions.Time_of_Capture | 3477 | 540 |  |
| Environmental_Conditions.Lighting | 3477 | 3 | 0.029 |
| Environmental_Conditions.Weather | 3477 | 3 | 0.026 |
| Plant_Health_Status | 3477 | 2 |  |
| Disease_Type | 3477 | 4 |  |
| Device_Specifications.Device_Name | 3477 | 1 |  |
| Device_Specifications.Sensor | 3477 | 1 |  |
| Device_Specifications.OS | 3477 | 1 |  |

- `meta.Disease_Type` disagrees with the folder label for 1344 files.
- `meta.Plant_Health_Status` disagrees with the folder label for 1342 files.
- metadata fields with one value for every file: {'meta.Device_Specifications.Device_Name': 'Redmi Note 10 5G', 'meta.Device_Specifications.Sensor': 'Sony IMX 582 1/2rr', 'meta.Device_Specifications.OS': 'Android'}.
- metadata field meta.Environmental_Conditions.Time_of_Capture: every timestamp falls on one date (2023-06-15T07:30:00+05:30 to 2023-06-15T20:00:00+05:30).

Cramér's V near 0 means the field is unrelated to the class.
