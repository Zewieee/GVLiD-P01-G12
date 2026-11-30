# RQ5: external validation on the shared labels healthy vs esca (mean ± sd over seeds)

| model | binary F1 GVLiD (h vs e) | binary F1 external | ΔF1 (GVLiD - external) | recall healthy ext | recall esca ext | 4-class pred = black rot / leaf blight (ext) |
|---|---|---|---|---|---|---|
| simple_cnn | 0.995 ± 0.002 | 0.648 ± 0.068 | 0.347 ± 0.068 | 0.422 ± 0.113 | 0.943 ± 0.022 | 0.471 ± 0.170 |
| mobilenetv3_small | 0.997 ± 0.002 | 0.766 ± 0.122 | 0.232 ± 0.121 | 0.687 ± 0.202 | 0.860 ± 0.040 | 0.294 ± 0.168 |
| resnet18 | 1.000 ± 0.000 | 0.791 ± 0.138 | 0.209 ± 0.138 | 0.702 ± 0.258 | 0.902 ± 0.027 | 0.356 ± 0.044 |
| convnext_tiny | 0.995 ± 0.002 | 0.922 ± 0.032 | 0.072 ± 0.033 | 0.970 ± 0.020 | 0.872 ± 0.088 | 0.177 ± 0.152 |

External set: Portela et al., Zenodo 10.5281/zenodo.17343474 (CC BY 4.0), 1024 px release; healthy 1122, esca 1000 images. In-domain reference: the healthy + esca images of the GVLiD IID test set (270 images). Models are the 4-class IID checkpoints, unchanged; the binary decision compares p(healthy) and p(esca) only. The last column is the share of external images whose 4-class prediction is a disease absent from the external label set. Downy mildew, powdery mildew and erineum mite images are not used.
