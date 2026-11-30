"""Final RQ1: compare the frozen IID split with a metadata-aware OOD split, from finished run folders only.

    python -m gvlid.final_analysis --runs-dir /content/drive/MyDrive/gvlid/runs --out results/final

Reads the test predictions of every finished run (DONE) for three split folders:
  --iid-split      the frozen IID control (midterm runs, unchanged)          -> F1_IID
  --ood-split      the OOD split (train and test domains disjoint)           -> F1_OOD
  --control-split  IID split with as many training images as the OOD split   -> F1_IID(size-matched)
and writes to --out:
  rq1_per_run.csv                 macro-F1, accuracy and per-class F1 of every run
  rq1_summary.{csv,md}            F1_IID, F1_OOD, ΔF1 = F1_IID - F1_OOD (seed-paired, mean ± sd, bootstrap 95% CI),
                                  and the size-matched ΔF1 = F1_IID(size-matched) - F1_OOD
  rq1_per_class.{csv,md}          per-class F1 under both protocols and its change
  rq1_ranking.md                  model rankings under each protocol, Kendall's tau, pairs that swap
  rq1_protocol_check.md           same hyperparameters across protocols, pretrained weights, T4, all seeds
  confusion_<split>.csv, figures/cm_<split>_<model>.png, figures/cm_grid_<split>.png, figures/rq1_f1.png
  failure_candidates.csv          every misclassified test image (IID and OOD) for the manual error audit

The two test sets are different images, so the ΔF1 interval resamples each test set independently (it is not
the paired bootstrap used for D1). Smoke-test runs are refused unless --include-smoke is given.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

from .classes import CLASS_NAMES, CLASS_TO_IDX
from .report import load_runs, md, order_models, plot_confusion

K = len(CLASS_NAMES)
# Blocks of config.yaml that must be identical for one model across protocols (the split file is the only change).
SAME_BLOCKS = ["data", "augment", "train", "model", "eval"]


def fast_macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
    return float(f1.mean())


def per_class_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)


def read_preds(run_dir: Path) -> pd.DataFrame:
    p = pd.read_csv(run_dir / "predictions_test.csv")
    p["y"] = p["true_label"].map(CLASS_TO_IDX).astype(int)
    p["yhat"] = p["pred_label"].map(CLASS_TO_IDX).astype(int)
    full = run_dir / "predictions_test_full.csv"
    if full.exists():
        extra = pd.read_csv(full)
        if "rel_path" in extra:
            p = p.merge(extra[["sample_id", "rel_path"]], on="sample_id", how="left")
    return p


def boot_indices(y: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Stratified resamples (within each class), so every class keeps its test size."""
    by_class = [np.flatnonzero(y == k) for k in range(K)]
    return [np.concatenate([rng.choice(ix, len(ix)) for ix in by_class if len(ix)]) for _ in range(n_boot)]


def pm(v, d: int = 3) -> str:
    v = pd.Series(v).dropna()
    if v.empty:
        return ""
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.iloc[0]:.{d}f}"


def config_signature(run_dir: Path) -> str:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    return json.dumps({k: cfg.get(k) for k in SAME_BLOCKS}, sort_keys=True, default=str)


def main() -> None:
    ap = argparse.ArgumentParser(description="RQ1: IID vs OOD comparison from finished runs.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--iid-split", default="iid_group_seed42")
    ap.add_argument("--ood-split", default="ood_vineyard_seed42")
    ap.add_argument("--control-split", default="iid_sizematched_vineyard_seed42")
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--include-smoke", action="store_true", help="allow smoke-test runs (code check only)")
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    names = {"iid": args.iid_split, "ood": args.ood_split, "control": args.control_split}
    runs = runs[runs["split_name"].isin(names.values())].copy()
    if runs.empty:
        raise SystemExit(f"[final] no finished runs for {list(names.values())} under {args.runs_dir}")
    if runs["smoke"].any() and not args.include_smoke:
        raise SystemExit("[final] smoke-test runs found; they are not results. Use --include-smoke with a separate --out.")
    banner = "**SMOKE TEST OUTPUT: checks the code only, these are not results.**\n\n" if runs["smoke"].any() else ""
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    role = {v: k for k, v in names.items()}
    runs["protocol"] = runs["split_name"].map(role)
    if not {"iid", "ood"} <= set(runs["protocol"]):
        raise SystemExit(f"[final] need runs for both {args.iid_split} and {args.ood_split}; "
                         f"found {sorted(runs['split_name'].unique())}")

    # ---- per run: metrics recomputed from the prediction files ----
    preds, rows = {}, []
    for _, r in runs.iterrows():
        p = read_preds(Path(r["dir"]))
        preds[(r["protocol"], r["model"], r["seed"])] = p
        f1c = per_class_f1(p["y"].to_numpy(), p["yhat"].to_numpy())
        rows.append({"protocol": r["protocol"], "split": r["split_name"], "model": r["model"], "seed": r["seed"],
                     "n_test": len(p), "accuracy": float((p["y"] == p["yhat"]).mean()),
                     "macro_f1": float(f1c.mean()), **{f"f1_{c}": f1c[i] for i, c in enumerate(CLASS_NAMES)},
                     "train_minutes": r["train_minutes"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"]})
    per_run = pd.DataFrame(rows).sort_values(["protocol", "model", "seed"])
    per_run.to_csv(args.out / "rq1_per_run.csv", index=False)
    models = order_models(set(per_run.loc[per_run["protocol"] == "iid", "model"]) &
                          set(per_run.loc[per_run["protocol"] == "ood", "model"]))

    # ---- summary: ΔF1 per model, seed-paired, with an unpaired bootstrap interval ----
    rng = np.random.default_rng(0)
    summary = []
    for m in models:
        row = {"model": m}
        f = {pr: per_run[(per_run["protocol"] == pr) & (per_run["model"] == m)].set_index("seed")["macro_f1"]
             for pr in ["iid", "ood", "control"]}
        seeds = sorted(set(f["iid"].index) & set(f["ood"].index))
        delta = f["iid"].loc[seeds] - f["ood"].loc[seeds]
        boots = []
        for s in seeds:
            a, b = preds[("iid", m, s)], preds[("ood", m, s)]
            ya, pa, yb, pb = (a["y"].to_numpy(), a["yhat"].to_numpy(), b["y"].to_numpy(), b["yhat"].to_numpy())
            ia, ib = boot_indices(ya, args.n_boot, rng), boot_indices(yb, args.n_boot, rng)
            boots.append([fast_macro_f1(ya[i], pa[i]) - fast_macro_f1(yb[j], pb[j]) for i, j in zip(ia, ib)])
        mean_boot = np.mean(np.array(boots), axis=0)  # ΔF1 averaged over seeds, per bootstrap replicate
        lo, hi = np.quantile(mean_boot, [0.025, 0.975])
        row.update({"seeds": len(seeds), "F1_IID": pm(f["iid"]), "F1_OOD": pm(f["ood"]),
                    "ΔF1 (IID - OOD)": pm(delta), "ΔF1 95% CI": f"[{lo:+.3f}, {hi:+.3f}]",
                    "dF1_mean": float(delta.mean()), "dF1_ci_low": float(lo), "dF1_ci_high": float(hi)})
        if len(f["control"]):
            cs = sorted(set(f["control"].index) & set(f["ood"].index))
            row.update({"F1_IID size-matched": pm(f["control"]),
                        "ΔF1 size-matched (control - OOD)": pm(f["control"].loc[cs] - f["ood"].loc[cs])})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / "rq1_summary.csv", index=False)
    show = summary.drop(columns=["dF1_mean", "dF1_ci_low", "dF1_ci_high"])
    n_iid = int(per_run.loc[per_run["protocol"] == "iid", "n_test"].iloc[0])
    n_ood = int(per_run.loc[per_run["protocol"] == "ood", "n_test"].iloc[0])
    (args.out / "rq1_summary.md").write_text(
        f"# RQ1: macro-F1 under IID and OOD evaluation (mean ± sd over seeds)\n\n{banner}" + md(show) +
        f"\n\nIID test: `{args.iid_split}`, {n_iid} images. OOD test: `{args.ood_split}`, {n_ood} images. "
        "ΔF1 is computed per seed (same seed under both protocols) and then averaged. The 95% interval resamples "
        f"each test set independently within each class ({args.n_boot} replicates); an interval that contains 0 "
        "means the data cannot tell the two protocols apart for that model. The size-matched column trains on as "
        "many IID images as the OOD training set, so it separates the domain shift from the smaller training set.\n",
        encoding="utf-8")

    # ---- per-class change ----
    pc = []
    for m in models:
        for c in CLASS_NAMES:
            a = per_run[(per_run["protocol"] == "iid") & (per_run["model"] == m)].set_index("seed")[f"f1_{c}"]
            b = per_run[(per_run["protocol"] == "ood") & (per_run["model"] == m)].set_index("seed")[f"f1_{c}"]
            s = sorted(set(a.index) & set(b.index))
            pc.append({"model": m, "class": c, "F1_IID": pm(a), "F1_OOD": pm(b), "ΔF1": pm(a.loc[s] - b.loc[s]),
                       "dF1_mean": float((a.loc[s] - b.loc[s]).mean())})
    pc = pd.DataFrame(pc)
    pc.to_csv(args.out / "rq1_per_class.csv", index=False)
    support = {pr: per_run.loc[per_run["protocol"] == pr].iloc[0] for pr in ["iid", "ood"]}
    sup_txt = "; ".join(f"{pr.upper()} test per class: " + ", ".join(
        f"{c} {int((preds[(pr, support[pr]['model'], support[pr]['seed'])]['true_label'] == c).sum())}" for c in CLASS_NAMES)
        for pr in ["iid", "ood"])
    (args.out / "rq1_per_class.md").write_text(
        f"# RQ1: per-class F1 change (ΔF1 = IID - OOD, mean ± sd over seeds)\n\n{banner}" +
        md(pc.drop(columns=["dF1_mean"])) + f"\n\n{sup_txt}.\n", encoding="utf-8")

    # ---- ranking consistency ----
    lines = [f"# RQ1: do model rankings change?\n\n{banner}"]
    means = per_run.groupby(["protocol", "model"])["macro_f1"].mean().unstack(0).reindex(models)
    for pr in ["iid", "ood", "control"]:
        if pr in means:
            order = means[pr].sort_values(ascending=False)
            lines.append(f"- {pr.upper()} ranking: " + " > ".join(f"{m} ({v:.3f})" for m, v in order.items()))
    for a, b in [("iid", "ood"), ("control", "ood")]:
        if a in means and b in means and len(models) >= 2:
            tau, p = kendalltau(means[a], means[b])
            swaps = [f"{x} / {y}" for i, x in enumerate(models) for y in models[i + 1:]
                     if np.sign(means.loc[x, a] - means.loc[y, a]) != np.sign(means.loc[x, b] - means.loc[y, b])]
            lines.append(f"- Kendall's tau {a.upper()} vs {b.upper()}: {tau:.2f} (p = {p:.2f}, {len(models)} models); "
                         f"pairs that swap: {', '.join(swaps) or 'none'}")
    lines.append("\nWith four models tau takes only a few values, so read the swapped pairs together with the "
                 "per-seed spread: a swap between models whose intervals overlap is not evidence of a ranking change.")
    (args.out / "rq1_ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- protocol check: only the split may differ between protocols ----
    pl, warn = ["# RQ1 protocol check\n", banner, "| split | model | seed | pretrained | device | epochs (max/run) | best epoch | same config as IID |",
                "|---|---|---|---|---|---|---|---|"], []
    ref = {}  # every IID run of a model must share one config; it is the reference for the other protocols
    for _, r in runs[runs["protocol"] == "iid"].iterrows():
        sig = config_signature(Path(r["dir"]))
        if ref.setdefault(r["model"], sig) != sig:
            warn.append(f"IID runs of {r['model']} do not share one config")
    for _, r in runs.sort_values(["protocol", "model", "seed"]).iterrows():
        d = Path(r["dir"])
        env = json.loads((d / "env.json").read_text())
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        same = ref.get(r["model"]) == config_signature(d)
        pl.append(f"| {r['split_name']} | {r['model']} | {r['seed']} | {cfg['model'].get('pretrained', False)} | "
                  f"{env.get('gpu', 'cpu')} | {cfg['train']['epochs']}/{r['epochs_run']} | {r['best_epoch']} | {same} |")
        if not same:
            warn.append(f"{r['split_name']} / {r['model']} seed {r['seed']}: config differs from the IID run")
        if env.get("gpu") is None and not r["smoke"]:
            warn.append(f"{r['split_name']} / {r['model']} seed {r['seed']}: not trained on a GPU")
    seeds = per_run.groupby(["protocol", "model"])["seed"].nunique().unstack(0)
    pl += ["", "Seeds per model and protocol:", "", md(seeds.reset_index())]
    if (seeds.fillna(0) < 3).any().any():
        warn.append("fewer than 3 seeds for some model/protocol (see table above)")
    pl += ["", "## Warnings", ""] + ([f"- {w}" for w in warn] or ["- none"])
    (args.out / "rq1_protocol_check.md").write_text("\n".join(pl) + "\n", encoding="utf-8")

    # ---- confusion matrices (summed over seeds) ----
    for pr in ["iid", "ood"]:
        rows, grid = [], []
        for m in models:
            cm = np.zeros((K, K), dtype=int)
            for (p_, m_, _), p in preds.items():
                if p_ == pr and m_ == m:
                    cm += np.bincount(p["y"] * K + p["yhat"], minlength=K * K).reshape(K, K)
            grid.append((m, cm))
            for i, t in enumerate(CLASS_NAMES):
                rows.append({"model": m, "true": t, **{f"pred_{c}": int(cm[i, j]) for j, c in enumerate(CLASS_NAMES)}})
            plot_confusion(cm, f"{m}, {names[pr]} test (summed over seeds)", figs / f"cm_{names[pr]}_{m}.png")
        pd.DataFrame(rows).to_csv(args.out / f"confusion_{names[pr]}.csv", index=False)
        fig, axes = plt.subplots(1, len(grid), figsize=(3.6 * len(grid), 3.6), squeeze=False)
        for ax, (m, cm) in zip(axes[0], grid):
            norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
            for i in range(K):
                for j in range(K):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if norm[i, j] > 0.5 else "black")
            ax.set_xticks(range(K), ["h", "br", "e", "lb"])
            ax.set_yticks(range(K), ["h", "br", "e", "lb"])
            ax.set_title(f"{m}\n{int(cm.trace())}/{int(cm.sum())} correct", fontsize=9)
            ax.set_xlabel("predicted")
        axes[0][0].set_ylabel("true")
        fig.suptitle(f"Confusion matrices, {names[pr]} test, summed over seeds")
        fig.tight_layout()
        fig.savefig(figs / f"cm_grid_{names[pr]}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---- main figure: macro-F1 per seed under each protocol ----
    prots = [p for p in ["iid", "control", "ood"] if p in set(per_run["protocol"])]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    marks = {"iid": ("o", "IID (frozen control)"), "control": ("s", "IID size-matched"), "ood": ("^", "OOD")}
    for k, pr in enumerate(prots):
        for i, m in enumerate(models):
            v = per_run[(per_run["protocol"] == pr) & (per_run["model"] == m)]["macro_f1"]
            x = i + (k - (len(prots) - 1) / 2) * 0.22
            ax.scatter([x] * len(v), v, marker=marks[pr][0], facecolors="none" if pr == "ood" else "black",
                       edgecolors="black", s=30, label=marks[pr][1] if i == 0 else None)
            ax.hlines(v.mean(), x - 0.08, x + 0.08, colors="black", linewidth=1.5)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("test macro-F1")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("Macro-F1 per seed (marks) and mean (bar)")
    fig.tight_layout()
    fig.savefig(figs / "rq1_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- failure candidates for the manual audit (both protocols) ----
    errs = []
    for (pr, m, s), p in preds.items():
        e = p[p["y"] != p["yhat"]].copy()
        e["protocol"], e["model"], e["seed"] = pr, m, s
        e["prob_true"] = [row[f"prob_{CLASS_NAMES[y]}"] for y, (_, row) in zip(e["y"], e.iterrows())]
        e["prob_pred"] = [row[f"prob_{CLASS_NAMES[y]}"] for y, (_, row) in zip(e["yhat"], e.iterrows())]
        errs.append(e)
    if errs:
        e = pd.concat(errs)
        n_runs = per_run.groupby("protocol").size().to_dict()
        agg = (e.groupby(["protocol", "sample_id"])
               .agg(true_label=("true_label", "first"),
                    most_common_pred=("pred_label", lambda x: x.value_counts().index[0]),
                    runs_wrong=("model", "size"), models_wrong=("model", lambda x: ",".join(sorted(set(x)))),
                    mean_prob_pred=("prob_pred", "mean"), mean_prob_true=("prob_true", "mean"),
                    domain_device=("domain_device", "first"), domain_lighting=("domain_lighting", "first"),
                    rel_path=("rel_path", "first") if "rel_path" in e else ("sample_id", "first"))
               .reset_index())
        agg["runs_total"] = agg["protocol"].map(n_runs)
        agg = agg.sort_values(["protocol", "runs_wrong", "mean_prob_pred"], ascending=[True, False, False])
        agg.to_csv(args.out / "failure_candidates.csv", index=False)

    print(show.to_string(index=False))
    print(f"[final] wrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
