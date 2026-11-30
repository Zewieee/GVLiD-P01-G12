"""Parameters, MACs and latency for each model config, measured the same way for every model.

    python -m gvlid.compute --configs configs/simple_cnn.yaml configs/resnet18.yaml ... --out runs/compute_t4.csv

MACs: torch.utils.flop_counter on a 1x3x224x224 input (FLOPs / 2), with timm's fused attention switched off
so attention matmuls are counted. Latency: model.eval() + inference_mode, input already on the device,
50 warm-up + 200 timed iterations, median and p90 ms per image, repeated 3 times (median of medians).
Weights do not change MACs or latency, so architectures are built without downloading checkpoints.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from .models import build_model, count_params
from .utils import env_info, load_config, resolve_device


def count_macs(model_cfg: dict, size: int) -> float:
    model = build_model(model_cfg, pretrained=False).eval()
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.randn(1, 3, size, size))
    return fc.get_total_flops() / 2


@torch.inference_mode()
def latency_ms(model, device, batch: int, size: int, warmup: int, iters: int, amp: bool) -> tuple[float, float]:
    x = torch.randn(batch, 3, size, size, device=device)
    times = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(iters):
            if device.type == "cuda":
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                model(x)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) / batch)
            else:
                t = time.perf_counter()
                model(x)
                times.append((time.perf_counter() - t) * 1000 / batch)
    return float(np.median(times)), float(np.percentile(times, 90))


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure params, MACs and latency.")
    ap.add_argument("--configs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--throughput-batch", type=int, default=64)
    args = ap.parse_args()
    device = resolve_device(args.device)
    env = env_info()
    rows = []
    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        mcfg, size = cfg["model"], cfg["data"]["image_size"]
        model = build_model(mcfg, pretrained=False).to(device).eval()
        row = {"model": mcfg["name"], "checkpoint": mcfg.get("timm_id", "none (from scratch)"),
               "params_M": round(count_params(model) / 1e6, 3), "GMACs": round(count_macs(mcfg, size) / 1e9, 4)}
        for amp in ([False, True] if device.type == "cuda" else [False]):
            meds, p90s = zip(*[latency_ms(model, device, 1, size, args.warmup, args.iters, amp) for _ in range(args.repeats)])
            tag = "amp_fp16" if amp else "fp32"
            row[f"latency_ms_bs1_{tag}_median"] = round(float(np.median(meds)), 3)
            row[f"latency_ms_bs1_{tag}_p90"] = round(float(np.median(p90s)), 3)
        tb, _ = latency_ms(model, device, args.throughput_batch, size, max(5, args.warmup // 10), max(10, args.iters // 10), False)
        row["throughput_img_per_s_fp32"] = round(1000 / tb, 1)
        row.update(device=env.get("gpu", "cpu"), torch=env["torch"], timm=env["timm"], repeats=args.repeats,
                   warmup=args.warmup, iters=args.iters)
        print(row)
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[compute] wrote {args.out}")


if __name__ == "__main__":
    main()
