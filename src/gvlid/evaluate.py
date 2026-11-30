"""Prediction, metrics, bootstrap intervals and prediction files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .classes import CLASS_NAMES, PRED_COLUMNS, PROB_COLUMNS

LABELS = list(range(len(CLASS_NAMES)))


@torch.inference_mode()
def predict(model, loader, device, amp: bool) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Return raw logits (float32, CPU), true labels and dataset row indices, in loader order."""
    model.eval()
    logits, labels, idx = [], [], []
    for x, y, i in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x)
        logits.append(out.float().cpu())
        labels.append(y.numpy())
        idx.append(i.numpy())
    return torch.cat(logits), np.concatenate(labels), np.concatenate(idx)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def classification_metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    out = {"n": int(len(y_true)), "accuracy": accuracy(y_true, y_pred), "macro_f1": macro_f1(y_true, y_pred),
           "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()}
    for i, c in enumerate(CLASS_NAMES):
        out.update({f"precision_{c}": float(p[i]), f"recall_{c}": float(r[i]), f"f1_{c}": float(f[i]),
                    f"support_{c}": int(s[i])})
    return out


def stratified_bootstrap_ci(y_true, y_pred, stat, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Resample within each class so every resample keeps the class counts (the test set is small)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    by_class = [np.flatnonzero(y_true == k) for k in LABELS]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class if len(ix)])
        vals[b] = stat(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def evaluate_split(logits: torch.Tensor, y_true: np.ndarray, n_boot: int) -> dict:
    y_pred = logits.argmax(1).numpy()
    m = classification_metrics(y_true, y_pred)
    if n_boot:
        m["macro_f1_ci95"] = stratified_bootstrap_ci(y_true, y_pred, macro_f1, n_boot)
        m["accuracy_ci95"] = stratified_bootstrap_ci(y_true, y_pred, accuracy, n_boot)
    return m


def write_predictions(out_dir: Path, split: str, rows: pd.DataFrame, logits: torch.Tensor, y_true: np.ndarray,
                      extra: dict) -> pd.DataFrame:
    """Write predictions_<split>.csv (exactly the brief's columns) and predictions_<split>_full.csv.

    rows: dataset rows in the same order as logits. Probabilities are the softmax of the raw logits (no calibration).
    """
    probs = torch.softmax(logits.float(), dim=1).numpy()
    if probs.shape[1] != len(CLASS_NAMES) or not np.allclose(probs.sum(1), 1.0, atol=1e-5):
        raise ValueError("probabilities do not have 4 columns summing to 1")
    if not np.array_equal(rows["label_idx"].to_numpy(), y_true):
        raise ValueError("row order and labels are out of sync")
    df = pd.DataFrame({"sample_id": rows["sample_id"].to_numpy(),
                       "true_label": [CLASS_NAMES[i] for i in y_true],
                       "pred_label": [CLASS_NAMES[i] for i in probs.argmax(1)]})
    for k, col in enumerate(PROB_COLUMNS):
        df[col] = probs[:, k]
    # metadata Device_Name is the same for every file, so the device domain is the EXIF camera ("no_exif" if absent)
    df["domain_device"] = rows["exif_device"].fillna("no_exif").to_numpy() if "exif_device" in rows else "no_exif"
    light = "meta.Environmental_Conditions.Lighting"
    df["domain_lighting"] = rows[light].fillna("unknown").to_numpy() if light in rows else "unknown"
    df[PRED_COLUMNS].to_csv(out_dir / f"predictions_{split}.csv", index=False)

    full = df.copy()
    for col in ["rel_path", "dup_group", "group_size", "leak_exact", "leak_group", "leak_same_label", "leak_other_label"]:
        if col in rows:
            full[col] = rows[col].to_numpy()
    for k, c in enumerate(CLASS_NAMES):
        full[f"logit_{c}"] = logits[:, k].numpy()
    for key, value in extra.items():
        full[key] = value
    full.to_csv(out_dir / f"predictions_{split}_full.csv", index=False)
    return df
