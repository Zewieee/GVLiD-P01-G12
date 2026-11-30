#!/usr/bin/env python3
"""Create (or check) the frozen GVLiD train/val/test splits from the audit manifest.

Two split files are written:

  iid_group_seed<S>.csv  OFFICIAL split for every reported result. Stratified by class at the level
                         of duplicate groups (from scripts/audit_gvlid.py), so byte-identical and
                         near-identical images never sit in two different splits. Groups whose
                         members carry different labels get split="conflict" and stay out of
                         train/val/test (they remain available as a diagnostic set). Column `use`
                         marks the one file per group that training and evaluation read by default.

  iid_naive_seed<S>.csv  COMPARISON ONLY. The literal reading of the brief: a stratified random split
                         of all files. Each val/test row records whether an identical file
                         (leak_exact) or any member of its duplicate group (leak_group) is in train, and
                         whether that member carries the same label (leak_same_label: inflates scores)
                         or another label (leak_other_label: conflict groups, deflates scores).
                         Never use it to choose models or hyperparameters for the main results.

Usage:
    python scripts/make_splits.py --manifest data/audit/manifest.csv --out-dir splits --seed 42
    python scripts/make_splits.py --manifest data/audit/manifest.csv --check splits/iid_group_seed42.csv

Commit the CSVs. They, not this script, are the source of truth: library versions can change
random draws, so never regenerate a split that results already depend on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
SPLITS = ["train", "val", "test"]
REQUIRED = ["sample_id", "rel_path", "label", "label_idx", "sha256", "dup_group", "group_conflict", "is_group_rep"]


def load_manifest(path: Path) -> pd.DataFrame:
    man = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in man.columns]
    if missing:
        sys.exit(f"[splits] manifest is missing columns {missing}; re-run scripts/audit_gvlid.py")
    for c in ["group_conflict", "is_group_rep"]:
        man[c] = man[c].astype(str).str.lower().eq("true")
    return man.sort_values("sample_id").reset_index(drop=True)


def group_split(man: pd.DataFrame, ratios: tuple[float, float, float], seed: int) -> pd.DataFrame:
    groups = (man[~man["group_conflict"]].groupby("dup_group")["label"].first()
              .reset_index().sort_values("dup_group").reset_index(drop=True))
    r_train, r_val, r_test = ratios
    trval, test = train_test_split(groups, test_size=r_test, stratify=groups["label"], random_state=seed)
    train, val = train_test_split(trval, test_size=r_val / (r_train + r_val), stratify=trval["label"],
                                  random_state=seed)
    split_of = {**dict.fromkeys(train["dup_group"], "train"), **dict.fromkeys(val["dup_group"], "val"),
                **dict.fromkeys(test["dup_group"], "test")}
    out = man[["sample_id", "rel_path", "label", "label_idx", "dup_group", "group_size", "is_group_rep",
               "group_conflict"]].copy()
    out["split"] = out["dup_group"].map(split_of).fillna("conflict")
    out["use"] = out["is_group_rep"] & out["split"].isin(SPLITS)
    return out


def naive_split(man: pd.DataFrame, ratios: tuple[float, float, float], seed: int) -> pd.DataFrame:
    r_train, r_val, r_test = ratios
    trval, test = train_test_split(man, test_size=r_test, stratify=man["label"], random_state=seed)
    train, val = train_test_split(trval, test_size=r_val / (r_train + r_val), stratify=trval["label"],
                                  random_state=seed)
    out = man[["sample_id", "rel_path", "label", "label_idx", "sha256", "dup_group", "group_conflict"]].copy()
    out["split"] = "train"
    out.loc[out["sample_id"].isin(val["sample_id"]), "split"] = "val"
    out.loc[out["sample_id"].isin(test["sample_id"]), "split"] = "test"
    tr = out[out["split"] == "train"]
    held = out["split"] != "train"
    out["leak_exact"] = held & out["sha256"].isin(set(tr["sha256"]))
    out["leak_group"] = held & out["dup_group"].isin(set(tr["dup_group"]))
    # Two opposite kinds of leak: a copy with the SAME label in train inflates scores (memorisation);
    # a copy with ANOTHER label in train (conflict groups) teaches the opposite answer and deflates them.
    same = set(zip(tr["dup_group"], tr["label"]))
    labels_in_train = tr.groupby("dup_group")["label"].agg(set).to_dict()
    pairs = list(zip(out["dup_group"], out["label"]))
    out["leak_same_label"] = held & np.array([p in same for p in pairs])
    out["leak_other_label"] = held & np.array([bool(labels_in_train.get(g, set()) - {lab}) for g, lab in pairs])
    out["use"] = True
    return out


def check_group_split(split: pd.DataFrame, man: pd.DataFrame) -> list[str]:
    errors = []
    unknown = set(split["sample_id"]) - set(man["sample_id"])
    if unknown:
        errors.append(f"{len(unknown)} sample_ids in the split are not in the manifest (dataset copy changed?)")
    missing = set(man["sample_id"]) - set(split["sample_id"])
    if missing:
        errors.append(f"{len(missing)} manifest files are absent from the split")
    merged = split.merge(man[["sample_id", "label", "sha256", "dup_group"]], on="sample_id",
                         suffixes=("", "_man"))
    if (merged["label"] != merged["label_man"]).any():
        errors.append("labels in the split differ from the manifest")
    if "dup_group" in split.columns and (merged["dup_group"] != merged["dup_group_man"]).any():
        n = int((merged["dup_group"] != merged["dup_group_man"]).sum())
        errors.append(f"{n} files have a different duplicate group than when the split was made "
                      "(different dataset copy or audit settings)")
    core = merged[merged["split"].isin(SPLITS)]
    for key in ["dup_group_man", "sha256"]:
        n_splits = core.groupby(key)["split"].nunique()
        if (n_splits > 1).any():
            errors.append(f"{int((n_splits > 1).sum())} {key.replace('_man', '')} values appear in more than one split")
    return errors


def md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def table(df: pd.DataFrame, value: str) -> pd.DataFrame:
    t = pd.crosstab(df["label"], df["split"]).reindex(index=CLASS_NAMES, fill_value=0)
    t = t.reindex(columns=[c for c in SPLITS + ["conflict"] if c in t.columns])
    t.loc["total"] = t.sum()
    t.columns.name, t.index.name = None, value
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description="Create or check frozen GVLiD splits.")
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--no-naive", action="store_true", help="skip the naive comparison split")
    ap.add_argument("--check", type=Path, help="verify an existing group split CSV against the manifest and exit")
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = ap.parse_args()

    man = load_manifest(args.manifest)
    if args.check:
        errors = check_group_split(pd.read_csv(args.check), man)
        print("\n".join(f"[splits] ERROR: {e}" for e in errors) or f"[splits] OK: {args.check} is consistent with {args.manifest}")
        sys.exit(1 if errors else 0)

    if abs(sum(args.ratios) - 1) > 1e-6:
        sys.exit(f"[splits] ratios must sum to 1, got {args.ratios}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    g_path = args.out_dir / f"iid_group_seed{args.seed}.csv"
    n_path = args.out_dir / f"iid_naive_seed{args.seed}.csv"
    for p in [g_path] + ([] if args.no_naive else [n_path]):
        if p.exists() and not args.force:
            sys.exit(f"[splits] {p} already exists. Splits are frozen once results depend on them; "
                     f"use --check to verify it, or --force if you really mean to replace it.")

    gs = group_split(man, tuple(args.ratios), args.seed)
    errors = check_group_split(gs, man)
    if errors:
        sys.exit("[splits] internal check failed: " + "; ".join(errors))
    gs.to_csv(g_path, index=False)
    used = table(gs[gs["use"] | (gs["split"] == "conflict")], "files used (1 per group)")
    all_files = table(gs, "all files incl. copies")
    summary = {"seed": args.seed, "ratios": args.ratios, "manifest": str(args.manifest),
               "group_split": {"file": str(g_path), "used_files": used.to_dict(), "all_files": all_files.to_dict()}}
    lines = [f"# GVLiD splits (seed {args.seed}, ratios {args.ratios})\n",
             f"## Official group split: `{g_path.name}`\n",
             "Unit = duplicate group; one representative file per group is used (`use == True`). "
             "`conflict` = groups holding the same image under different labels, kept out of train/val/test.\n",
             md(used), "\nAll files including copies (copies follow their group):\n", md(all_files), "\n"]

    if not args.no_naive:
        ns = naive_split(man, tuple(args.ratios), args.seed)
        ns.to_csv(n_path, index=False)
        held = ns[ns["split"] != "train"]
        cols = ["leak_exact", "leak_group", "leak_same_label", "leak_other_label"]
        leak = held.groupby(["split", "label"])[cols].mean().mul(100).round(1)
        overall = held.groupby("split")[cols].mean().mul(100).round(1)
        summary["naive_split"] = {"file": str(n_path), "files": table(ns, "files").to_dict(),
                                  "pct_heldout_with_copy_in_train": overall.to_dict(orient="index")}
        lines += [f"## Naive comparison split: `{n_path.name}`\n",
                  "Stratified random split of all files, as the brief literally describes. "
                  "Percent of val/test files whose identical copy (`leak_exact`) or duplicate-group member "
                  "(`leak_group`) is in train; `leak_same_label` = that member has the same label (inflates "
                  "scores), `leak_other_label` = it has another label (conflict groups; deflates scores):\n",
                  md(overall), "\nBy class:\n", md(leak), "\n"]

    (args.out_dir / f"splits_summary_seed{args.seed}.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out_dir / f"splits_summary_seed{args.seed}.json").write_text(json.dumps(summary, indent=2, default=str),
                                                                      encoding="utf-8")
    print("\n".join(lines))
    print(f"[splits] wrote {g_path}" + ("" if args.no_naive else f", {n_path}") + " and summaries")


if __name__ == "__main__":
    main()
