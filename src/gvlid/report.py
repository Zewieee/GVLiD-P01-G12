"""Aggregate finished run folders into tables and figures. Reads only files written by gvlid.train / gvlid.compute.

    python -m gvlid.report --runs-dir runs --compute runs/compute_t4.csv --out results

Writes results/tables/{baselines_iid,per_class_iid,runs_ci,compute,leakage_comparison}.{csv,md},
results/figures/{cm_<model>,tradeoff_macro_f1_vs_gmacs,val_curves}.png and copies the required
prediction CSVs to results/predictions/. Smoke-test runs are refused unless --include-smoke is given,
so tiny test runs can never end up in the real results.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .classes import CLASS_NAMES

MODEL_ORDER = ["simple_cnn", "mobilenetv3_small", "resnet18", "convnext_tiny", "deit_tiny"]


def md(df: pd.DataFrame) -> str:
    d = df.reset_index() if df.index.name else df
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def pm(values: pd.Series, digits: int = 3) -> str:
    v = values.dropna()
    if v.empty:
        return ""
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.iloc[0]:.{digits}f}"


def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for done in sorted(runs_dir.glob("*/*/seed*/DONE")):
        d = done.parent
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        test = json.loads((d / "metrics_test.json").read_text())
        timing = json.loads((d / "timing.json").read_text())
        row = {"split_name": d.parent.parent.name, "model": d.parent.name, "seed": int(d.name[4:]), "dir": str(d),
               "smoke": bool(cfg.get("run", {}).get("smoke")), "checkpoint": cfg["model"].get("timm_id", "none (from scratch)"),
               "pretrained": cfg["model"].get("pretrained", False), "accuracy": test["accuracy"], "macro_f1": test["macro_f1"],
               "macro_f1_ci95": test.get("macro_f1_ci95"), "accuracy_ci95": test.get("accuracy_ci95"), "n_test": test["n"],
               "confusion": np.array(test["confusion"]), "train_minutes": timing["train_minutes"],
               "epochs_run": timing["epochs_run"], "best_epoch": timing["best_epoch"],
               "peak_gpu_memory_mb": timing.get("peak_gpu_memory_mb")}
        for c in CLASS_NAMES:
            for m in ("precision", "recall", "f1"):
                row[f"{m}_{c}"] = test[f"{m}_{c}"]
        rows.append(row)
    return pd.DataFrame(rows)


def order_models(models) -> list[str]:
    return sorted(models, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, mat, sub in [(axes[0], cm, "counts (summed over seeds)"), (axes[1], norm, "row-normalised (recall)")]:
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                txt = f"{mat[i, j]:.0f}" if mat is cm else f"{mat[i, j]:.2f}"
                ax.text(j, i, txt, ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(4), CLASS_NAMES, rotation=30, ha="right")
        ax.set_yticks(range(4), CLASS_NAMES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(sub, fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate runs into tables and figures.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--compute", type=Path, default=None, help="CSV from python -m gvlid.compute")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--main-split", default="iid_group_seed42", help="split folder used for the main tables")
    ap.add_argument("--naive-split", default="iid_naive_seed42")
    ap.add_argument("--splits-dir", type=Path, default=Path("splits"), help="where the split CSVs (with leak flags) live")
    ap.add_argument("--include-smoke", action="store_true", help="allow smoke-test runs (for checking the code only)")
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    if runs.empty:
        raise SystemExit(f"[report] no finished runs (DONE) under {args.runs_dir}")
    if runs["smoke"].any() and not args.include_smoke:
        raise SystemExit("[report] smoke-test runs found; they are not results. Use a separate --runs-dir, "
                         "or pass --include-smoke with a separate --out to check the code.")
    banner = "**SMOKE TEST OUTPUT: checks the code only, these are not results.**\n\n" if runs["smoke"].any() else ""
    tabs, figs, preds = args.out / "tables", args.out / "figures", args.out / "predictions"
    for p in (tabs, figs, preds):
        p.mkdir(parents=True, exist_ok=True)

    main = runs[runs["split_name"] == args.main_split]
    if main.empty:
        raise SystemExit(f"[report] no runs for main split {args.main_split}; found {sorted(runs['split_name'].unique())}")
    compute = pd.read_csv(args.compute) if args.compute and args.compute.exists() else None

    # ---- main table ----
    rows = []
    for m in order_models(main["model"].unique()):
        r = main[main["model"] == m]
        row = {"model": m, "checkpoint": r["checkpoint"].iloc[0], "seeds": len(r)}
        if compute is not None and m in set(compute["model"]):
            c = compute.set_index("model").loc[m]
            row.update({"params (M)": c["params_M"], "GMACs": c["GMACs"],
                        "latency ms (bs1, fp32)": c.get("latency_ms_bs1_fp32_median", "")})
        row.update({"train time (min)": pm(r["train_minutes"], 1), "accuracy": pm(r["accuracy"]),
                    "macro-F1": pm(r["macro_f1"])})
        for c in CLASS_NAMES:
            row[f"F1 {c}"] = pm(r[f"f1_{c}"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(tabs / "baselines_iid.csv", index=False)
    (tabs / "baselines_iid.md").write_text(
        f"# Test results on `{args.main_split}` (mean ± sd over seeds)\n\n{banner}" + md(table) +
        f"\n\nTest set: {int(main['n_test'].iloc[0])} images (one per duplicate group). Checkpoint selected on "
        "validation macro-F1. Per-run 95% bootstrap intervals: `runs_ci.md`.\n", encoding="utf-8")

    # ---- per class and per run ----
    pc = []
    for m in order_models(main["model"].unique()):
        r = main[main["model"] == m]
        for c in CLASS_NAMES:
            pc.append({"model": m, "class": c, "precision": pm(r[f"precision_{c}"]), "recall": pm(r[f"recall_{c}"]),
                       "F1": pm(r[f"f1_{c}"])})
    pd.DataFrame(pc).to_csv(tabs / "per_class_iid.csv", index=False)
    (tabs / "per_class_iid.md").write_text(f"# Per-class test metrics on `{args.main_split}`\n\n{banner}" +
                                           md(pd.DataFrame(pc)) + "\n", encoding="utf-8")
    ci = runs.copy()
    ci["macro-F1 [95% CI]"] = [f"{f:.3f} [{c[0]:.3f}, {c[1]:.3f}]" if c else f"{f:.3f}" for f, c in zip(ci["macro_f1"], ci["macro_f1_ci95"])]
    ci["accuracy [95% CI]"] = [f"{a:.3f} [{c[0]:.3f}, {c[1]:.3f}]" if c else f"{a:.3f}" for a, c in zip(ci["accuracy"], ci["accuracy_ci95"])]
    ci = ci.sort_values(["split_name", "model", "seed"])[["split_name", "model", "seed", "macro-F1 [95% CI]", "accuracy [95% CI]",
                                                          "best_epoch", "epochs_run", "train_minutes", "peak_gpu_memory_mb"]]
    ci.to_csv(tabs / "runs_ci.csv", index=False)
    (tabs / "runs_ci.md").write_text("# Every run, with stratified bootstrap 95% intervals\n\n" + banner + md(ci) + "\n",
                                     encoding="utf-8")
    if compute is not None:
        (tabs / "compute.md").write_text("# Compute (measured with `python -m gvlid.compute`)\n\n" + md(compute) + "\n",
                                         encoding="utf-8")

    # ---- confusion matrices (summed over seeds) ----
    for m in order_models(main["model"].unique()):
        cm = np.sum(np.stack(main.loc[main["model"] == m, "confusion"].to_list()), axis=0)
        plot_confusion(cm, f"{m} on {args.main_split}" + (" (SMOKE TEST)" if banner else ""), figs / f"cm_{m}.png")

    # ---- validation curves (seed 0 or first seed) ----
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in order_models(main["model"].unique()):
        d = Path(main[main["model"] == m].sort_values("seed")["dir"].iloc[0])
        h = pd.read_csv(d / "history.csv")
        ax.plot(h["epoch"], h["val_macro_f1"], marker=".", label=m)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Validation macro-F1 per epoch (first seed)")
    ax.legend(fontsize=8)
    fig.savefig(figs / "val_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- accuracy-compute trade-off ----
    if compute is not None:
        agg = main.groupby("model")["macro_f1"].agg(["mean", "std"]).join(compute.set_index("model"), how="inner")
        if not agg.empty:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.errorbar(agg["GMACs"], agg["mean"], yerr=agg["std"].fillna(0), fmt="o", capsize=4)
            lat = "latency_ms_bs1_fp32_median"
            for m, r in agg.iterrows():
                label = f"{m}\n{r['params_M']:.1f}M" + (f", {r[lat]:.1f} ms" if lat in r and pd.notna(r[lat]) else "")
                ax.annotate(label, (r["GMACs"], r["mean"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
            front = agg.sort_values("GMACs")
            best_so_far, pareto = -1, []
            for m, r in front.iterrows():
                if r["mean"] > best_so_far:
                    pareto.append(m)
                    best_so_far = r["mean"]
            ax.plot(agg.loc[pareto, "GMACs"], agg.loc[pareto, "mean"], "--", color="grey", label="Pareto front")
            ax.set_xscale("log")
            ax.set_xlabel("GMACs per 224x224 image (log scale)")
            ax.set_ylabel("test macro-F1 (mean ± sd over seeds)")
            ax.set_title("Accuracy vs compute" + (" (SMOKE TEST)" if banner else ""))
            ax.legend(fontsize=8)
            fig.savefig(figs / "tradeoff_macro_f1_vs_gmacs.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # ---- leakage comparison: naive split vs group split ----
    naive = runs[runs["split_name"] == args.naive_split]
    if not naive.empty:
        flags = None
        split_csv = args.splits_dir / f"{args.naive_split}.csv"
        if split_csv.exists():
            flags = pd.read_csv(split_csv)
            if not {"leak_same_label", "leak_other_label"} <= set(flags.columns):
                flags = None
        rows, per_class = [], []
        for m in order_models(naive["model"].unique()):
            entry = {"model": m, "group split macro-F1": pm(main.loc[main["model"] == m, "macro_f1"]),
                     "naive split macro-F1": pm(naive.loc[naive["model"] == m, "macro_f1"])}
            group_recall = {c: main.loc[main["model"] == m, f"recall_{c}"].mean() for c in CLASS_NAMES}
            for d in naive.loc[naive["model"] == m, "dir"]:
                p = pd.read_csv(Path(d) / "predictions_test_full.csv")
                if flags is not None:
                    p = p.drop(columns=[c for c in ("leak_same_label", "leak_other_label") if c in p]).merge(
                        flags[["sample_id", "leak_same_label", "leak_other_label"]], on="sample_id", how="left")
                if not {"leak_same_label", "leak_other_label"} <= set(p.columns):
                    continue
                same = p["leak_same_label"].astype(str).str.lower().eq("true")
                other = p["leak_other_label"].astype(str).str.lower().eq("true")
                p["kind"] = np.select([same & other, same, other], ["both", "same-label copy", "other-label copy"], "clean")
                p["correct"] = p["true_label"] == p["pred_label"]
                for (c, kind), g in p.groupby(["true_label", "kind"]):
                    per_class.append({"model": m, "class": c, "kind": kind, "n": len(g), "recall": g["correct"].mean()})
                for c in CLASS_NAMES:
                    per_class.append({"model": m, "class": c, "kind": "group split (no copies)", "n": np.nan,
                                      "recall": group_recall[c]})
            rows.append(entry)
        lt = pd.DataFrame(rows)
        lt.to_csv(tabs / "leakage_comparison.csv", index=False)
        text = ["# What a file-level random split does to the scores\n", banner, md(lt), ""]
        if per_class:
            pc = pd.DataFrame(per_class).groupby(["model", "class", "kind"]).agg(n=("n", "mean"), recall=("recall", "mean"))
            wide = pc["recall"].round(3).astype(str) + pc["n"].map(lambda v: "" if pd.isna(v) else f" (n={v:.0f})")
            wide = wide.unstack("kind").fillna("")
            order = [k for k in ["group split (no copies)", "clean", "same-label copy", "other-label copy", "both"] if k in wide.columns]
            text += ["Recall within each class on the naive test split, by what sits in the naive training set "
                     "(the class mix differs a lot between these groups, so compare across a row, not down a column):\n",
                     md(wide[order].reset_index()), "",
                     "- same-label copy: an identical/near-identical image with the same label is in train; this "
                     "inflates scores (memorisation).",
                     "- other-label copy: the same image is in train under another label (conflict groups); this "
                     "deflates scores because the model learned the opposite answer.",
                     "- The overall naive-split macro-F1 mixes both effects, so it can even be lower than the group split."]
        else:
            text.append("(the naive split file has no leak_same_label / leak_other_label columns; re-run make_splits.py)")
        (tabs / "leakage_comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    # ---- required prediction files ----
    for _, r in runs.iterrows():
        dst = preds / r["split_name"]
        dst.mkdir(exist_ok=True)
        for split in ("val", "test"):
            shutil.copy(Path(r["dir"]) / f"predictions_{split}.csv", dst / f"{r['model']}_seed{r['seed']}_{split}.csv")
    print(table.to_string(index=False))
    print(f"[report] wrote tables to {tabs}, figures to {figs}, predictions to {preds}")


if __name__ == "__main__":
    main()
