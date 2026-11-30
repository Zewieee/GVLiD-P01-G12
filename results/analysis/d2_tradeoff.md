# D2: performance-compute trade-off


| model | macro_f1_mean | params_M | GMACs | latency_ms_bs1_fp32_median |
|---|---|---|---|---|
| simple_cnn | 0.95 | 1.174 | 0.6467 | 1.093 |
| resnet18 | 0.981 | 11.179 | 1.8136 | 3.203 |
| mobilenetv3_small | 0.943 | 1.522 | 0.0555 | 5.07 |
| convnext_tiny | 0.966 | 27.823 | 4.4548 | 6.126 |

Pareto-efficient (no other model is at least as accurate and cheaper, cost = latency_ms_bs1_fp32_median): simple_cnn, resnet18.
Criterion (declare it in docs/decisions.md before looking): cheapest model whose mean macro-F1 is at least the lower 95% bound of the best model (resnet18, 0.952) -> **resnet18**.
Latency device: Tesla T4.
