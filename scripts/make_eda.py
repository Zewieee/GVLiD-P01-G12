#!/usr/bin/env python3
"""Midterm part A: dataset analysis figures and tables, generated from the audit manifest and splits.

Usage:
    python scripts/make_eda.py --manifest data/audit/manifest.csv --split splits/iid_group_seed42.csv \
        --naive-split splits/iid_naive_seed42.csv --out results

Writes results/figures/eda_*.png and results/tables/*.md|csv. Deterministic (fixed seeds).
Every number shown in the slides for part A should come from these files.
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
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
COLORS = {"healthy": "#4c9f50", "black_rot": "#3b3b3b", "esca": "#b5523b", "leaf_blight": "#d4a017"}
LIGHT = "meta.Environmental_Conditions.Lighting"
WEATHER = "meta.Environmental_Conditions.Weather"
VINEYARD = "meta.Location.Vineyard"


def md(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[eda] wrote {path}")


def cramers_v(a, b) -> float:
    ct = pd.crosstab(a, b).to_numpy().astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def thumb(root: Path, rel: str, size: int = 160) -> np.ndarray:
    with Image.open(root / rel) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))


def stratified_bootstrap(y, p, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    groups = [np.flatnonzero(y == k) for k in range(len(CLASS_NAMES))]
    vals = [stat(y[i], p[i]) for i in
            (np.concatenate([rng.choice(g, len(g)) for g in groups if len(g)]) for _ in range(n))]
    return np.quantile(vals, [0.025, 0.975])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    ap.add_argument("--audit-summary", type=Path, default=Path("data/audit/audit_summary.json"))
    ap.add_argument("--split", type=Path, default=Path("splits/iid_group_seed42.csv"))
    ap.add_argument("--naive-split", type=Path, default=Path("splits/iid_naive_seed42.csv"))
    ap.add_argument("--image-root", type=Path, default=None,
                    help="folder holding the class folders (default: class_root from the audit summary)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    for c in ["group_conflict", "is_group_rep"]:
        man[c] = man[c].astype(str).str.lower().eq("true")
    summary = json.loads(args.audit_summary.read_text())
    root = args.image_root or Path(summary["class_root"])
    split = pd.read_csv(args.split)
    split["use"] = split["use"].astype(str).str.lower().eq("true")
    figs, tabs = args.out / "figures", args.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    man["label"] = pd.Categorical(man["label"], CLASS_NAMES, ordered=True)

    # ---------- 1. dataset summary table ----------
    used = split[split["use"]]
    t = pd.DataFrame({
        "files": man.groupby("label", observed=False).size(),
        "distinct files (SHA-256)": man.groupby("label", observed=False)["sha256"].nunique(),
        "duplicate groups": man.groupby("label", observed=False)["dup_group"].nunique(),
        "independent groups (no label conflict)": man[~man["group_conflict"]].groupby("label", observed=False)["dup_group"].nunique(),
        "files in conflicting groups": man[man["group_conflict"]].groupby("label", observed=False).size(),
        "train": used[used["split"] == "train"].groupby("label").size(),
        "val": used[used["split"] == "val"].groupby("label").size(),
        "test": used[used["split"] == "test"].groupby("label").size(),
    }).reindex(CLASS_NAMES).fillna(0).astype(int)
    t.loc["total"] = [len(man), man["sha256"].nunique(), man["dup_group"].nunique(),
                      man.loc[~man["group_conflict"], "dup_group"].nunique(), int(man["group_conflict"].sum()),
                      int((used["split"] == "train").sum()), int((used["split"] == "val").sum()),
                      int((used["split"] == "test").sum())]
    t.index.name = "class"
    t.to_csv(tabs / "dataset_summary.csv")
    sizes = ", ".join(f"{k} ({v} files)" for k, v in summary["image_sizes"].items())
    imb_files = t.loc[CLASS_NAMES, "files"].max() / t.loc[CLASS_NAMES, "files"].min()
    imb_groups = (t.loc[CLASS_NAMES, "independent groups (no label conflict)"].max()
                  / t.loc[CLASS_NAMES, "independent groups (no label conflict)"].min())
    (tabs / "dataset_summary.md").write_text(
        "# Dataset summary (GVLiD)\n\n" + md(t) +
        f"\n\nImage sizes: {sizes}; modes: {summary['image_modes']}.\n"
        f"Imbalance (largest/smallest class): {imb_files:.2f}x by files, {imb_groups:.1f}x by independent groups.\n"
        "train/val/test count one representative file per group of the official split (seed 42).\n",
        encoding="utf-8")
    print(f"[eda] wrote {tabs / 'dataset_summary.md'}")

    # ---------- 2. class distribution: files vs distinct vs independent groups ----------
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = ["files", "distinct files (SHA-256)", "independent groups (no label conflict)"]
    x = np.arange(len(CLASS_NAMES))
    for k, c in enumerate(cols):
        vals = t.loc[CLASS_NAMES, c].to_numpy()
        bars = ax.bar(x + (k - 1) * 0.27, vals, width=0.27, label=c, color=["#9ecae1", "#4292c6", "#08519c"][k])
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("count")
    ax.set_title("Class distribution: raw files vs distinct images vs independent groups")
    ax.legend(fontsize=8)
    save(fig, figs / "eda_class_distribution.png")

    # ---------- 3. sample grid per class (fixed seed, representatives from train/val/test) ----------
    reps = used.merge(man[["sample_id", "rel_path"]].rename(columns={"rel_path": "rp"}), on="sample_id")
    n_per = 8
    fig, axes = plt.subplots(len(CLASS_NAMES), n_per, figsize=(n_per * 1.6, len(CLASS_NAMES) * 1.75))
    for r, c in enumerate(CLASS_NAMES):
        sample = reps[reps["label"] == c].sample(n_per, random_state=0)
        for k, row in enumerate(sample.itertuples()):
            ax = axes[r, k]
            ax.imshow(thumb(root, row.rp))
            ax.set_xticks([]), ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(c, fontsize=10)
    fig.suptitle("Random examples per class (seed 0, one file per duplicate group)", y=1.0)
    save(fig, figs / "eda_class_grid.png")

    # ---------- 4. conflicting duplicates: same picture, different labels ----------
    conf = man[man["group_conflict"]].sort_values("sample_id")
    shown = []
    for labels, g in conf.groupby("group_labels", observed=True):
        gid = sorted(g["dup_group"].unique())[0]
        members = conf[conf["dup_group"] == gid].drop_duplicates("label").sort_values("label")
        shown.append((labels, members.head(2)))
    fig, axes = plt.subplots(len(shown), 2, figsize=(5.2, 2.7 * len(shown)))
    axes = np.atleast_2d(axes)
    for r, (labels, members) in enumerate(shown):
        for k, row in enumerate(members.itertuples()):
            axes[r, k].imshow(thumb(root, row.rel_path, 240))
            axes[r, k].set_title(f"folder: {row.label}\n{row.filename}", fontsize=8)
            axes[r, k].axis("off")
    fig.suptitle("Same image filed under two classes (one example per label pair)", y=1.0, fontsize=10)
    save(fig, figs / "eda_conflict_pairs.png")
    conf_tab = (man[man["group_conflict"]].groupby("group_labels")
                .agg(groups=("dup_group", "nunique"), files=("sample_id", "size")))
    conf_tab.index.name = "labels in group"
    (tabs / "conflict_groups.md").write_text("# Duplicate groups with conflicting labels\n\n" + md(conf_tab) + "\n",
                                             encoding="utf-8")

    # ---------- 5. duplicate group sizes ----------
    g = man.groupby("dup_group").agg(size=("sample_id", "size"), label=("label", "first"),
                                     conflict=("group_conflict", "first"))
    g = g[~g["conflict"]]
    bins = pd.cut(g["size"], [0, 1, 2, 4, 8, 100], labels=["1", "2", "3-4", "5-8", "9+"])
    ct = pd.crosstab(g["label"], bins).reindex(CLASS_NAMES).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    left = np.zeros(len(CLASS_NAMES))
    for k, col in enumerate(ct.columns):
        ax.barh(CLASS_NAMES, ct[col], left=left, label=f"{col} file(s)", color=plt.cm.Blues(0.3 + 0.15 * k))
        left += ct[col].to_numpy()
    ax.invert_yaxis()
    ax.set_xlabel("independent groups")
    ax.set_title("How many copies each image has (groups without label conflict)")
    ax.legend(fontsize=8, title="group size", title_fontsize=8)
    save(fig, figs / "eda_duplicate_groups.png")

    # ---------- 6. acquisition traces ----------
    exif = pd.crosstab(man["exif_device"], man["label"]).reindex(columns=CLASS_NAMES, fill_value=0)
    dpi = pd.crosstab(man["dpi"].fillna("none"), man["label"]).reindex(columns=CLASS_NAMES, fill_value=0)
    stats = man.groupby("label", observed=False)[["brightness", "saturation", "sharpness"]].agg(["mean", "std"]).round(2)
    stats.columns = [f"{a} {b}" for a, b in stats.columns]
    (tabs / "acquisition_traces.md").write_text(
        "# Acquisition traces by class (all files)\n\nEXIF camera (Make Model):\n\n" + md(exif) +
        "\n\nJPEG DPI field:\n\n" + md(dpi) +
        "\n\nGlobal statistics on a 256 px copy (brightness = mean luma 0-255, saturation 0-1, "
        "sharpness = variance of the Laplacian):\n\n" + md(stats) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, tab, title in [(axes[0, 0], exif, "EXIF camera by class"), (axes[0, 1], dpi, "JPEG DPI by class")]:
        bottom = np.zeros(len(CLASS_NAMES))
        for k, (name, row) in enumerate(tab.iterrows()):
            ax.bar(CLASS_NAMES, row.to_numpy(), bottom=bottom, label=name, color=plt.cm.Set2(k))
            bottom += row.to_numpy()
        ax.set_title(title)
        ax.legend(fontsize=8)
    for ax, col, title in [(axes[1, 0], "brightness", "Mean brightness (luma)"),
                           (axes[1, 1], "sharpness", "Sharpness (Laplacian variance, log scale)")]:
        data = [man.loc[man["label"] == c, col] for c in CLASS_NAMES]
        bp = ax.boxplot(data, tick_labels=CLASS_NAMES, showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], CLASS_NAMES):
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.6)
        ax.set_title(title)
        if col == "sharpness":
            ax.set_yscale("log")
    fig.suptitle("Acquisition traces differ by class (possible shortcuts)")
    fig.tight_layout()
    save(fig, figs / "eda_acquisition_traces.png")

    # ---------- 7. metadata distributions and checks ----------
    meta_rows = []
    for col in [c for c in man.columns if c.startswith("meta.")]:
        vals = man[col].dropna()
        n_u = vals.astype(str).nunique()
        v = cramers_v(man.loc[vals.index, "label"].astype(str), vals.astype(str)) if 2 <= n_u <= 60 and "Disease" not in col and "Health" not in col else np.nan
        meta_rows.append({"field": col.replace("meta.", ""), "non-null": len(vals), "distinct values": n_u,
                          "Cramér's V with class": "" if np.isnan(v) else round(v, 3)})
    mt = pd.DataFrame(meta_rows)
    m = summary.get("metadata", {})
    notes = [f"- `{m.get('disease_field')}` disagrees with the folder label for {m.get('label_disagreements')} files.",
             f"- `{m.get('health_field')}` disagrees with the folder label for {m.get('health_disagreements')} files."]
    notes += [f"- {w}" for w in summary["warnings"] if w.startswith("metadata field")]
    (tabs / "metadata_checks.md").write_text(
        "# Metadata (metadata.json) sanity checks\n\n" + md(mt, index=False) + "\n\n" + "\n".join(notes) +
        "\n\nCramér's V near 0 means the field is unrelated to the class.\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, col, title in [(axes[0], LIGHT, "metadata Lighting"), (axes[1], WEATHER, "metadata Weather")]:
        tab = pd.crosstab(man["label"], man[col], normalize="index").reindex(CLASS_NAMES)
        left = np.zeros(len(CLASS_NAMES))
        for k, cat in enumerate(tab.columns):
            ax.barh(CLASS_NAMES, tab[cat], left=left, label=cat, color=plt.cm.Pastel1(k))
            left += tab[cat].to_numpy()
        ax.invert_yaxis()
        ax.set_xlabel("share of files")
        ax.set_title(f"{title} (Cramér's V {cramers_v(man['label'].astype(str), man[col].astype(str)):.3f})")
        ax.legend(fontsize=7, loc="lower right")
    vc = man[VINEYARD].value_counts()
    axes[2].bar(range(len(vc)), vc.to_numpy(), color="#7f7f7f")
    axes[2].set_title(f"files per metadata vineyard ({len(vc)} vineyards)")
    axes[2].set_xlabel("vineyard (sorted)")
    fig.suptitle("Metadata fields are near-uniform and unrelated to class", y=1.02)
    fig.tight_layout()
    save(fig, figs / "eda_metadata.png")

    # ---------- 8. naive split leakage ----------
    if args.naive_split.exists():
        ns = pd.read_csv(args.naive_split)
        cols = [c for c in ["leak_exact", "leak_group", "leak_same_label", "leak_other_label"] if c in ns.columns]
        for c in cols:
            ns[c] = ns[c].astype(str).str.lower().eq("true")
        held = ns[ns["split"] == "test"]
        lk = held.groupby("label")[cols].mean().mul(100).round(1).reindex(CLASS_NAMES)
        lk.loc["all test files"] = held[cols].mean().mul(100).round(1)
        names = {"leak_exact": "% identical file in train", "leak_group": "% any group member in train",
                 "leak_same_label": "% same-label copy in train", "leak_other_label": "% other-label copy in train"}
        lk.columns = [names[c] for c in cols]
        lk.index.name = "naive test split"
        (tabs / "naive_split_leakage.md").write_text(
            "# Leakage of a file-level random split (comparison only)\n\n" + md(lk) +
            "\n\nA same-label copy in train inflates scores (memorisation); an other-label copy (the conflict "
            "groups) deflates them. The official split groups duplicates, so all of this is 0 there by construction.\n",
            encoding="utf-8")

    # ---------- 9. shortcut probe: class from global image statistics only ----------
    feats = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "brightness", "saturation"]
    d = used.merge(man[["sample_id"] + feats + ["sharpness"]], on="sample_id")
    d["log_sharpness"] = np.log(d["sharpness"])
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    rows = []
    for name, cols in [("all global statistics", feats + ["log_sharpness"]),
                       ("sharpness only (acquisition)", ["log_sharpness"]),
                       ("brightness only (acquisition)", ["brightness"]),
                       ("colour means and stds only", ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"])]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(tr[cols], tr["label_idx"])
        pred = clf.predict(te[cols])
        f1 = lambda a, b: f1_score(a, b, labels=list(range(4)), average="macro", zero_division=0)
        lo, hi = stratified_bootstrap(te["label_idx"].to_numpy(), pred, f1)
        rows.append({"features": name, "test macro-F1": round(f1(te["label_idx"], pred), 3),
                     "95% CI": f"[{lo:.3f}, {hi:.3f}]", "test accuracy": round(accuracy_score(te["label_idx"], pred), 3)})
    probe = pd.DataFrame(rows)
    (tabs / "shortcut_probe.md").write_text(
        "# Shortcut probe: predicting the class from global image statistics\n\n"
        "Logistic regression (standardised, class-balanced) trained on the train split and scored on the test "
        "split of the official group split, one file per group. Features are whole-image averages, so they "
        "carry no lesion shape. Chance macro-F1 = 0.25.\n\n" + md(probe, index=False) +
        "\n\nCaveat: colour statistics also reflect symptoms (red-brown lesions), so colour alone is not pure "
        "shortcut evidence; sharpness and brightness are acquisition properties.\n", encoding="utf-8")
    print(probe.to_string(index=False))
    print("[eda] done")


if __name__ == "__main__":
    main()
