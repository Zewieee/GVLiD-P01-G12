# Draft answers D1-D4 (rewrite in your own words; every number links to a file)




**D1.** Highest mean test macro-F1: resnet18 (0.981, 3 seed(s)). Versus convnext_tiny: difference -0.005, 95% CI [-0.047, 0.036] (not resolved). Source: `d1_ranking.md`.

**D2.** Pareto-efficient: simple_cnn, resnet18; by the declared criterion the choice is resnet18 (3.2 ms, macro-F1 0.981). Source: `d2_tradeoff.md`.

**D3.** Most frequent confusion: black_rot -> leaf_blight (mean rate 0.08 across models). On the 178 esca|leaf_blight conflict images: simple_cnn predicts esca 171 / leaf_blight 5; mobilenetv3_small predicts esca 178 / leaf_blight 0; resnet18 predicts esca 176 / leaf_blight 2; convnext_tiny predicts esca 177 / leaf_blight 0. Source: `d3_confusions.md` and the galleries.

**D4.** Whole-image statistics alone reach macro-F1 0.665 [0.589, 0.741] (sharpness alone 0.410 [0.353, 0.474]). Occlusion (resnet18): original 0.979 [0.947, 1.000], centre hidden 0.811 [0.733, 0.879] (mostly healthy (54%)), surroundings hidden 0.881 [0.835, 0.923]. Add the manual tags once filled in. Use 'suggests', not 'proves'. Sources: `d4_probe.md`, `d4_occlusion.md`, `d4_exif_slices.md`.
