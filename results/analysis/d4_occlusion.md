# D4 (b): occlusion test (first seed of each model, test split)

| model | original macro-F1 | original most predicted | centre_masked macro-F1 | centre_masked most predicted | border_masked macro-F1 | border_masked most predicted |
|---|---|---|---|---|---|---|
| simple_cnn | 0.917 [0.861, 0.967] | healthy (53%) | 0.127 [0.098, 0.155] | leaf_blight (93%) | 0.368 [0.305, 0.427] | leaf_blight (73%) |
| mobilenetv3_small | 0.950 [0.896, 0.993] | healthy (53%) | 0.792 [0.717, 0.862] | healthy (54%) | 0.770 [0.704, 0.825] | healthy (55%) |
| resnet18 | 0.979 [0.947, 1.000] | healthy (53%) | 0.811 [0.733, 0.879] | healthy (54%) | 0.881 [0.835, 0.923] | healthy (56%) |
| convnext_tiny | 0.984 [0.950, 1.000] | healthy (54%) | 0.900 [0.832, 0.958] | healthy (54%) | 0.982 [0.949, 1.000] | healthy (54%) |

Both masks hide 50% of the image area, filled with the ImageNet mean colour. centre_masked hides the centre (where the leaf usually is) and keeps the surroundings; border_masked keeps only the centre. Chance macro-F1 = 0.25.

How to read it: compare the two drops. If hiding the centre costs little while hiding the surroundings costs a lot, the model leans on context (hands, framing, background). If hiding the centre collapses performance, the model needs the central region. A large flat patch is itself an unusual input, which is why the most-predicted class is shown: a collapse to one class says the mask confuses the model, not which cue it uses. Leaves are not always centred, so this test is coarse.
