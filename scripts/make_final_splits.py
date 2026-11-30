"""Create the Final (RQ1) splits from the frozen IID group split, and report their validity BEFORE any training.

    python scripts/make_final_splits.py

Reads   splits/iid_group_seed42.csv (frozen IID control, never changed) and data/audit/manifest.csv.
Writes  splits/ood_vineyard_seed42.csv            main OOD split: test = 7 held-out vineyards
        splits/ood_lighting_seed42.csv            secondary OOD split: test = "Partly cloudy" (midterm proposal)
        splits/iid_sizematched_vineyard_seed42.csv IID control with as many training images as the vineyard split
        splits/iid_sizematched_lighting_seed42.csv IID control with as many training images as the lighting split
        results/final/ood_domains.md and ood_domains.csv  (counts per domain, class mix, validity checks)

Rules (same as the IID split, so only the test domain changes):
- the 2,044 independent images of the IID split (one per duplicate group, conflict groups excluded) are reused;
- a duplicate group gets the metadata of its representative file (copies inside a group often carry other
  metadata, see the consistency check in the report), and all files of a group follow the representative;
- the test domain is disjoint from the training domain on the chosen variable;
- validation comes from the training domain only (stratified by class, same 15 / 85 ratio as the IID split);
- the size-matched control keeps the IID validation and test sets and draws a stratified subset of the IID
  training set with the same size as the OOD training set, so a drop is not just "less training data".

Existing files are never overwritten (results may depend on them); pass --force only before any training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
SPLITS = ["train", "val", "test"]
LIGHT = "meta.Environmental_Conditions.Lighting"
WEATHER = "meta.Environmental_Conditions.Weather"
VINEYARD = "meta.Location.Vineyard"
VAL_SHARE = 0.15 / 0.85          # IID split: 70 / 15 / 15, so val = 15/85 of train + val
N_TEST_VINEYARDS = 7             # a quarter of the 28 vineyards
MIN_TEST_PER_CLASS = 20          # held-out vineyards are redrawn until every class has at least this many images
LIGHT_TEST_VALUE = "Partly cloudy"


def md(df: pd.DataFrame) -> str:
    d = df.reset_index() if df.index.name else df
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    t = pd.crosstab(a, b)
    return float(np.sqrt(chi2_contingency(t)[0] / (t.values.sum() * (min(t.shape) - 1))))


def load(split_file: Path, manifest_file: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    iid = pd.read_csv(split_file)
    for c in ["use", "is_group_rep", "group_conflict"]:
        iid[c] = iid[c].astype(str).str.lower().eq("true")
    man = pd.read_csv(manifest_file, low_memory=False)
    keep = ["sample_id", "sha256", "brightness", LIGHT, WEATHER, VINEYARD]
    full = iid.merge(man[keep], on="sample_id", how="left", validate="one_to_one")
    if full[[LIGHT, VINEYARD]].isna().any().any():
        sys.exit("[final-splits] some files have no lighting or vineyard metadata")
    reps = full[full["use"]].copy()
    if reps["dup_group"].duplicated().any() or len(reps) != 2044:
        sys.exit(f"[final-splits] expected 2,044 representatives (one per group), found {len(reps)}")
    return full, reps


def assign(full: pd.DataFrame, rep_split: pd.Series, domain_of_rep: pd.Series, name: str) -> pd.DataFrame:
    """Give every file the split of its group's representative; conflict groups stay 'conflict'."""
    by_group = pd.Series(rep_split.values, index=full.loc[rep_split.index, "dup_group"])
    dom_group = pd.Series(domain_of_rep.values, index=full.loc[domain_of_rep.index, "dup_group"])
    out = full[["sample_id", "rel_path", "label", "label_idx", "dup_group", "group_size", "is_group_rep",
                "group_conflict"]].copy()
    out["split"] = out["dup_group"].map(by_group).fillna("conflict")
    out.loc[out["group_conflict"], "split"] = "conflict"
    out["use"] = out["is_group_rep"] & out["split"].isin(SPLITS) & ~out["group_conflict"]
    out["domain"] = out["dup_group"].map(dom_group).fillna("")
    out.attrs["name"] = name
    return out


def ood_split(full, reps, test_mask: pd.Series, domain_values: pd.Series, seed: int, name: str) -> pd.DataFrame:
    train_dom = reps[~test_mask]
    tr, va = train_test_split(train_dom, test_size=VAL_SHARE, stratify=train_dom["label"], random_state=seed)
    split = pd.Series("test", index=reps.index)
    split[tr.index], split[va.index] = "train", "val"
    return assign(full, split, domain_values, name)


def size_matched(full, reps, n_train: int, seed: int, name: str) -> pd.DataFrame:
    split = reps["split"].copy()
    train = reps[reps["split"] == "train"]
    keep, _ = train_test_split(train, train_size=n_train, stratify=train["label"], random_state=seed)
    split[train.index.difference(keep.index)] = "unused"
    out = assign(full, split, pd.Series("iid", index=reps.index), name)
    out.loc[out["split"] == "unused", "use"] = False
    return out


def pick_vineyards(reps: pd.DataFrame, seed: int) -> tuple[list[str], int]:
    counts = pd.crosstab(reps[VINEYARD], reps["label"]).reindex(columns=CLASS_NAMES, fill_value=0)
    names = np.array(sorted(counts.index, key=lambda v: int(v.split("_")[-1])))
    rng = np.random.default_rng(seed)
    for draw in range(1, 10001):
        pick = rng.choice(names, N_TEST_VINEYARDS, replace=False)
        if (counts.loc[pick].sum() >= MIN_TEST_PER_CLASS).all():
            return sorted(pick.tolist(), key=lambda v: int(v.split("_")[-1])), draw
    sys.exit("[final-splits] no vineyard draw satisfies the per-class minimum")


def class_table(split: pd.DataFrame) -> pd.DataFrame:
    u = split[split["use"]]
    t = pd.crosstab(u["split"], u["label"]).reindex(index=SPLITS, columns=CLASS_NAMES, fill_value=0)
    t["total"] = t.sum(axis=1)
    t.index.name = "split (independent images)"
    return t


def checks(split: pd.DataFrame, full: pd.DataFrame, variable: str | None) -> list[tuple[str, str, bool]]:
    s = split.merge(full[["sample_id", "sha256"]], on="sample_id")
    u = s[s["use"]]
    res = []
    core = s[s["split"].isin(SPLITS)]
    res.append(("duplicate groups in more than one split", str(int((core.groupby("dup_group")["split"].nunique() > 1).sum())),
                bool((core.groupby("dup_group")["split"].nunique() <= 1).all())))
    res.append(("identical files (SHA-256) in more than one split", str(int((core.groupby("sha256")["split"].nunique() > 1).sum())),
                bool((core.groupby("sha256")["split"].nunique() <= 1).all())))
    res.append(("conflict groups used", str(int(s.loc[s["group_conflict"], "use"].sum())), not s.loc[s["group_conflict"], "use"].any()))
    n_min = int(u[u["split"] == "test"]["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).min())
    res.append(("smallest class in the test set", str(n_min), n_min >= 10))
    if variable:
        dom = u.groupby("split")["domain"].agg(set)
        shared = (dom["train"] | dom["val"]) & dom["test"]
        res.append((f"{variable} values shared by train/val and test", ", ".join(sorted(shared)) or "none", not shared))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Create the Final OOD splits and size-matched IID controls.")
    ap.add_argument("--iid-split", type=Path, default=Path("splits/iid_group_seed42.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("splits"))
    ap.add_argument("--report-dir", type=Path, default=Path("results/final"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite existing Final split files (only before training)")
    args = ap.parse_args()

    full, reps = load(args.iid_split, args.manifest)
    names = {k: args.out_dir / f"{k}_seed{args.seed}.csv" for k in
             ["ood_vineyard", "ood_lighting", "iid_sizematched_vineyard", "iid_sizematched_lighting"]}
    existing = [str(p) for p in names.values() if p.exists()]
    if existing and not args.force:
        sys.exit(f"[final-splits] {existing} already exist; results may depend on them. Not overwritten.")

    test_vineyards, draws = pick_vineyards(reps, args.seed)
    vy = ood_split(full, reps, reps[VINEYARD].isin(test_vineyards), reps[VINEYARD], args.seed, "ood_vineyard")
    li = ood_split(full, reps, reps[LIGHT].eq(LIGHT_TEST_VALUE), reps[LIGHT], args.seed, "ood_lighting")
    ctrl = {}
    for key, ood in [("vineyard", vy), ("lighting", li)]:
        n_train = int((ood["use"] & ood["split"].eq("train")).sum())
        ctrl[key] = size_matched(full, reps, n_train, args.seed, f"iid_sizematched_{key}")
    out = {"ood_vineyard": vy, "ood_lighting": li,
           "iid_sizematched_vineyard": ctrl["vineyard"], "iid_sizematched_lighting": ctrl["lighting"]}

    # ---- validity report (written before any training) ----
    iid = full.copy()
    iid["domain"] = "iid"
    lines = ["# Final splits: domains, class distribution and validity checks", "",
             "Generated by `scripts/make_final_splits.py` before any Final training. Counts are independent images "
             "(one file per duplicate group, conflict groups excluded), as in the IID split.", ""]
    rows = []
    for key, s in [("iid_group (control, frozen)", iid)] + list(out.items()):
        t = class_table(s)
        for sp, r in t.iterrows():
            rows.append({"split_file": key, "split": sp, **r.to_dict()})
    args.report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.report_dir / "ood_domains.csv", index=False)

    lines += ["## Main OOD split: held-out vineyards", "",
              f"Test domain: {', '.join(test_vineyards)} ({N_TEST_VINEYARDS} of 28 vineyards, drawn with seed "
              f"{args.seed}; draw {draws} was the first with at least {MIN_TEST_PER_CLASS} images of every class). "
              "Training and validation use the other 21 vineyards.", "", md(class_table(vy)), ""]
    lines += ["## Secondary OOD split: lighting", "",
              f"Test domain: \"{LIGHT_TEST_VALUE}\" (proposed at the midterm). Training and validation: "
              "\"Natural sunlight\" and \"Overcast\".", "", md(class_table(li)), ""]
    lines += ["## Size-matched IID controls", "",
              "Same validation and test sets as the frozen IID split; the training set is a stratified subset of the "
              "IID training set with the size of the matching OOD training set.", ""]
    for key in ["vineyard", "lighting"]:
        lines += [f"`iid_sizematched_{key}`", "", md(class_table(ctrl[key])), ""]

    lines += ["## Validity checks", "", "| split | check | value | pass |", "|---|---|---|---|"]
    for key, s, var in [("ood_vineyard", vy, "vineyard"), ("ood_lighting", li, "lighting"),
                        ("iid_sizematched_vineyard", ctrl["vineyard"], None),
                        ("iid_sizematched_lighting", ctrl["lighting"], None)]:
        for name, value, ok in checks(s, full, var):
            lines.append(f"| {key} | {name} | {value} | {'yes' if ok else '**NO**'} |")
    li_u = li[li["use"]].merge(full[["sample_id", VINEYARD]], on="sample_id")
    shared_vy = set(li_u.loc[li_u["split"] != "test", VINEYARD]) & set(li_u.loc[li_u["split"] == "test", VINEYARD])
    vy_u = vy[vy["use"]].merge(full[["sample_id", LIGHT]], on="sample_id")
    shared_li = set(vy_u.loc[vy_u["split"] != "test", LIGHT]) & set(vy_u.loc[vy_u["split"] == "test", LIGHT])
    lines += ["", f"- Location: the vineyard split shares no vineyard between training and test. The lighting split "
              f"shares {len(shared_vy)} of 28 vineyards, so it does not rule out location leakage.",
              f"- The vineyard split shares {len(shared_li)} of 3 lighting values between training and test.",
              "- Subject leakage: the dataset has no leaf ID (the paper photographs both sides of a leaf), so two photos "
              "of the same leaf can still fall in different domains. Duplicate groups never do.", ""]

    # ---- does the metadata describe the images? ----
    multi = full[full["group_size"] > 1]
    lines += ["## Does the metadata describe the images?", "",
              "If a variable is a real acquisition condition, copies of the same photo should share it, and it should "
              "leave a trace in the pixels. Both checks below use files from the audit manifest.", "",
              "| variable | duplicate groups (2+ files) with more than one value | Cramér's V with class (2,044 images) | "
              "mean brightness by value | Kruskal-Wallis p (brightness) |", "|---|---|---|---|---|"]
    for col, label in [(LIGHT, "lighting"), (WEATHER, "weather"), (VINEYARD, "vineyard")]:
        k = multi.groupby("dup_group")[col].nunique()
        groups = [g["brightness"].to_numpy() for _, g in reps.groupby(col)]
        means = "; ".join(f"{v} {b:.1f}" for v, b in reps.groupby(col)["brightness"].mean().items()) if col != VINEYARD else "28 values"
        lines.append(f"| {label} | {int((k > 1).sum())} of {len(k)} ({(k > 1).mean():.1%}) | {cramers_v(reps[col], reps['label']):.3f} | "
                     f"{means} | {kruskal(*groups).pvalue:.3f} |")
    lines += ["", "Reading: most copies of one photo carry different lighting, weather and vineyard values, and the mean "
              "brightness does not differ between lighting values. The metadata therefore probably does not describe "
              "the images, and an OOD split built on it is close to a random group split. A small ΔF1 would then say "
              "more about the metadata than about robustness.", ""]
    (args.report_dir / "ood_domains.md").write_text("\n".join(lines), encoding="utf-8")

    for key, s in out.items():
        s.to_csv(names[key], index=False)
    print("\n".join(lines))
    print(f"\n[final-splits] wrote {', '.join(str(p) for p in names.values())} and {args.report_dir}/ood_domains.md")


if __name__ == "__main__":
    main()
