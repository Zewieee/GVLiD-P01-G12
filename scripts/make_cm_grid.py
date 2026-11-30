"""2x2 grid of row-normalised confusion matrices (test set, 3 seeds summed per model) for the slides.

    python scripts/make_cm_grid.py

Reads results/predictions/iid_group_seed42/*_test.csv; writes results/figures/cm_grid_iid.png and
results/tables/confusion_counts_iid.md (the summed counts behind the figure).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["healthy", "black_rot", "esca", "leaf_blight"]
SHORT = ["healthy", "black rot", "esca", "leaf blight"]
MODELS = [("resnet18", "ResNet-18"), ("convnext_tiny", "ConvNeXt-Tiny"),
          ("simple_cnn", "Simple CNN"), ("mobilenetv3_small", "MobileNetV3-Small")]
BG, INK, MUTED, ACCENT = "#F4F3EB", "#173D32", "#596A60", "#B25134"


def counts(model: str) -> np.ndarray:
    cm = np.zeros((4, 4), dtype=int)
    for f in sorted((ROOT / "results/predictions/iid_group_seed42").glob(f"{model}_seed*_test.csv")):
        d = pd.read_csv(f)
        for t, p in zip(d["true_label"], d["pred_label"]):
            cm[CLASSES.index(t), CLASSES.index(p)] += 1
    return cm


def main() -> None:
    font = ROOT / "output/presentation/fonts/Manrope.ttf"
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    cmap = LinearSegmentedColormap.from_list("cream_green", [BG, "#8FB3A3", INK])
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.2), facecolor=BG)
    md = ["# Confusion counts on the test set (`iid_group_seed42`, seeds 0-2 summed)\n",
          "Rows = true class, columns = predicted class. From `results/predictions/iid_group_seed42/*_test.csv`.\n"]
    for ax, (key, name) in zip(axes.flat, MODELS):
        cm = counts(key)
        rate = cm / cm.sum(1, keepdims=True)
        ax.set_facecolor(BG)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                if cm[i, j] == 0:
                    continue
                if i == j:  # correct: recall and count
                    ax.text(j, i, f"{rate[i, j]:.0%}\n{cm[i, j]}", ha="center", va="center", fontsize=15,
                            color=BG if rate[i, j] > 0.5 else INK)
                else:  # error: count only (a rounded 0% would hide it)
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=19, color=ACCENT,
                            fontweight="bold")
        ax.set_xticks(range(4), SHORT, fontsize=14, color=INK)
        ax.set_yticks(range(4), SHORT if ax is axes.flat[0] else [], fontsize=14, color=INK)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{name}  ·  {int(np.trace(cm))}/{int(cm.sum())} correct", fontsize=16, color=INK,
                     fontweight="bold", pad=10)
        ax.set_xlabel("predicted", fontsize=13, color=MUTED)
        if ax is axes.flat[0]:
            ax.set_ylabel("true", fontsize=13, color=MUTED)
        md.append(f"\n## {name}\n\n| true \\ predicted | " + " | ".join(SHORT) + " |\n|---|---|---|---|---|")
        md += [f"| {SHORT[i]} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(4)]
    fig.tight_layout(w_pad=2)
    out = ROOT / "results/figures/cm_grid_iid.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    (ROOT / "results/tables/confusion_counts_iid.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[cm] wrote {out}")


if __name__ == "__main__":
    main()
