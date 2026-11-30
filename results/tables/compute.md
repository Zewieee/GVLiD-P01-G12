# Compute (measured with `python -m gvlid.compute`)

| model | checkpoint | params_M | GMACs | latency_ms_bs1_fp32_median | latency_ms_bs1_fp32_p90 | latency_ms_bs1_amp_fp16_median | latency_ms_bs1_amp_fp16_p90 | throughput_img_per_s_fp32 | device | torch | timm | repeats | warmup | iters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple_cnn | none (from scratch) | 1.174 | 0.6467 | 1.093 | 1.422 | 1.472 | 1.671 | 2474.2 | Tesla T4 | 2.11.0+cu130 | 1.0.30 | 3 | 50 | 200 |
| resnet18 | resnet18.tv_in1k | 11.179 | 1.8136 | 3.203 | 3.357 | 3.313 | 3.775 | 1023.8 | Tesla T4 | 2.11.0+cu130 | 1.0.30 | 3 | 50 | 200 |
| mobilenetv3_small | mobilenetv3_small_100.lamb_in1k | 1.522 | 0.0555 | 5.07 | 5.767 | 6.773 | 7.667 | 4179.4 | Tesla T4 | 2.11.0+cu130 | 1.0.30 | 3 | 50 | 200 |
| convnext_tiny | convnext_tiny.fb_in1k | 27.823 | 4.4548 | 6.126 | 6.615 | 8.329 | 8.896 | 241.0 | Tesla T4 | 2.11.0+cu130 | 1.0.30 | 3 | 50 | 200 |
