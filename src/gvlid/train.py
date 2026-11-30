"""Train one model on one split with one seed, then evaluate val and test once. Writes a self-describing run folder.

Colab (T4):
    python -m gvlid.train --config configs/resnet18.yaml --split-file splits/iid_group_seed42.csv --seed 0 \
        --image-dir /content/cache256 --runs-dir /content/drive/MyDrive/gvlid/runs
Local smoke test (CPU, no downloads):
    python -m gvlid.train --config configs/resnet18.yaml --split-file splits/iid_group_seed42.csv --seed 0 \
        --data-root data/DNN --runs-dir /tmp/gvlid_smoke --smoke --no-pretrained

Model selection uses validation macro-F1 only. The test split is predicted exactly once, after training.
If <run>/DONE exists the run is skipped, so the Colab loop can be restarted after a disconnect.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from .classes import CLASS_NAMES, NUM_CLASSES
from .data import find_class_root, load_split, make_loaders, smoke_subset
from .evaluate import accuracy, evaluate_split, macro_f1, predict, write_predictions
from .models import build_model, count_params, param_groups
from .utils import env_info, load_config, resolve_device, save_json, save_yaml, set_seed


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train and evaluate one GVLiD run.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split-file", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image-dir", type=Path, help="256 px cache from `python -m gvlid.cache` (fast)")
    src.add_argument("--data-root", type=Path, help="original dataset folder (any parent of the class folders)")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the code end to end")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests only)")
    ap.add_argument("--force", action="store_true", help="re-run even if DONE exists")
    return ap.parse_args()


def lr_lambda(warmup_steps: int, total_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    tr, model_cfg = cfg["train"], cfg["model"]
    if args.no_pretrained:
        model_cfg["pretrained"] = False
    if args.smoke:
        tr.update(epochs=1, batch_size=8, amp=False, patience=1, warmup_epochs=0)
        cfg["data"]["num_workers"] = 0
        cfg["eval"].update(bootstrap=200, save_checkpoint=False)
    split_name = args.split_file.stem
    cfg["run"] = {"seed": args.seed, "split_file": str(args.split_file), "smoke": args.smoke,
                  "config_file": str(args.config)}

    run_dir = args.runs_dir / split_name / model_cfg["name"] / f"seed{args.seed}"
    if (run_dir / "DONE").exists() and not args.force:
        print(f"[train] skip {run_dir}: DONE exists")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu") if args.smoke else resolve_device(args.device)
    generator = set_seed(args.seed)
    save_json(env_info(), run_dir / "env.json")
    save_yaml(cfg, run_dir / "config.yaml")

    # ---- data ----
    df = load_split(args.split_file, cfg["data"]["manifest"])
    if args.smoke:
        df = smoke_subset(df)
    class_root = None if args.image_dir else find_class_root(args.data_root)
    loaders = make_loaders(cfg, df, args.image_dir, class_root, generator, tr["batch_size"],
                           cfg["data"]["num_workers"], pin_memory=device.type == "cuda")
    counts = np.bincount(df.loc[df["split"] == "train", "label_idx"], minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError(f"a class has no training rows: {dict(zip(CLASS_NAMES, counts))}")
    weights = counts.sum() / (NUM_CLASSES * counts) if tr["class_weighting"] == "inverse_frequency" else np.ones(NUM_CLASSES)
    save_json({"rule": tr["class_weighting"], "train_counts": dict(zip(CLASS_NAMES, counts.tolist())),
               "weights": dict(zip(CLASS_NAMES, weights.round(4).tolist()))}, run_dir / "class_weights.json")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    # ---- model and optimiser ----
    model = build_model(model_cfg).to(device)
    channels_last = bool(tr.get("channels_last")) and device.type == "cuda"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(param_groups(model, tr["weight_decay"]), lr=tr["lr"])
    steps = len(loaders["train"])
    sched = LambdaLR(opt, lr_lambda(steps * tr["warmup_epochs"], steps * tr["epochs"]))
    amp = bool(tr["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"[train] {model_cfg['name']} | {split_name} | seed {args.seed} | {device} | "
          f"train/val/test = {[len(loaders[s].dataset) for s in ('train', 'val', 'test')]}")

    # ---- training: select the epoch with the best validation macro-F1 ----
    history, best, bad = [], {"f1": -1.0, "epoch": 0, "state": None, "seconds": 0.0}, 0
    t_start = time.perf_counter()
    for epoch in range(1, tr["epochs"] + 1):
        t_epoch = time.perf_counter()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
        logits, y_val, _ = predict(model, loaders["val"], device, amp)
        val_loss = F.cross_entropy(logits, torch.as_tensor(y_val), weight=criterion.weight.float().cpu()).item()
        pred = logits.argmax(1).numpy()
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": loss_sum / n_seen,
               "val_loss": val_loss, "val_accuracy": accuracy(y_val, pred), "val_macro_f1": macro_f1(y_val, pred),
               "epoch_seconds": time.perf_counter() - t_epoch}
        history.append(row)
        print(f"[train] epoch {epoch:3d} loss {row['train_loss']:.4f} val_loss {val_loss:.4f} "
              f"val_acc {row['val_accuracy']:.4f} val_macroF1 {row['val_macro_f1']:.4f} ({row['epoch_seconds']:.0f}s)")
        if row["val_macro_f1"] > best["f1"]:
            best = {"f1": row["val_macro_f1"], "epoch": epoch, "state": copy.deepcopy(model.state_dict()),
                    "seconds": time.perf_counter() - t_start}
            bad = 0
        else:
            bad += 1
            if bad >= tr["patience"]:
                print(f"[train] early stop: no val macro-F1 gain for {bad} epochs")
                break
    train_seconds = time.perf_counter() - t_start
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    model.load_state_dict(best["state"])
    if cfg["eval"]["save_checkpoint"]:
        torch.save({"state_dict": best["state"], "config": cfg, "best_epoch": best["epoch"]}, run_dir / "best.pt")

    # ---- final evaluation: val, then test (the only time test is read) ----
    t_eval = time.perf_counter()
    extra = {"model": model_cfg["name"], "seed": args.seed, "split_name": split_name}
    for split in ("val", "test"):
        logits, y, idx = predict(model, loaders[split], device, amp)
        rows = loaders[split].dataset.df.iloc[idx]
        metrics = evaluate_split(logits, y, cfg["eval"]["bootstrap"])
        save_json(metrics, run_dir / f"metrics_{split}.json")
        write_predictions(run_dir, split, rows, logits, y, extra)
        if split == "test":
            print(f"[train] test macro-F1 {metrics['macro_f1']:.4f} accuracy {metrics['accuracy']:.4f}")

    save_json({
        "train_seconds": round(train_seconds, 2), "train_minutes": round(train_seconds / 60, 3),
        "epochs_run": len(history), "best_epoch": best["epoch"], "seconds_to_best_epoch": round(best["seconds"], 2),
        "eval_seconds": round(time.perf_counter() - t_eval, 2), "device": str(device),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
        "params": count_params(model), "best_val_macro_f1": best["f1"],
    }, run_dir / "timing.json")
    (run_dir / "DONE").write_text(datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(f"[train] wrote {run_dir}")


if __name__ == "__main__":
    main()
