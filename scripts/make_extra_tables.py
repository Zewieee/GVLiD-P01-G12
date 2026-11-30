"""Two small evidence tables used in docs/midterm_answers.md, generated from committed files only.

    python scripts/make_extra_tables.py

- results/tables/errors_per_run.md: test errors per run and black rot / leaf blight hits (from prediction CSVs).
- results/tables/leaf_blight_exif_vs_conflict.md: EXIF camera of leaf blight files vs. conflict-group membership.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def errors_per_run() -> str:
    rows = []
    for f in sorted((ROOT / "results" / "predictions" / "iid_group_seed42").glob("*_test.csv")):
        model, seed = f.name.removesuffix("_test.csv").rsplit("_seed", 1)
        d = pd.read_csv(f)
        row = {"model": model, "seed": int(seed), "test images": len(d),
               "errors": int((d["true_label"] != d["pred_label"]).sum())}
        for c in ("black_rot", "leaf_blight"):
            x = d[d["true_label"] == c]
            row[f"{c} correct"] = f"{int((x['pred_label'] == c).sum())}/{len(x)}"
        rows.append(row)
    return ("# Test errors per run (`iid_group_seed42`)\n\nCounted from `results/predictions/iid_group_seed42/*_test.csv`.\n\n"
            + md(pd.DataFrame(rows)) + "\n")


def leaf_blight_exif() -> str:
    m = pd.read_csv(ROOT / "data" / "audit" / "manifest.csv")
    lb = m[m["label"] == "leaf_blight"].copy()
    lb["conflict"] = lb["group_conflict"].astype(str).str.lower().eq("true").map(
        {True: "in a conflict group", False: "not in a conflict group"})
    t = pd.crosstab(lb["exif_device"].fillna("no_exif"), lb["conflict"]).reset_index()
    return ("# Leaf blight files: EXIF camera vs. conflict-group membership\n\nAll leaf blight files, from "
            "`data/audit/manifest.csv`. Conflict groups hold the same image under two labels (mostly esca|leaf_blight); "
            "esca files carry no EXIF.\n\n" + md(t) + "\n")


def lighting_domains() -> str:
    """Independent groups per metadata lighting value (candidate OOD split for the Final)."""
    sp = pd.read_csv(ROOT / "splits" / "iid_group_seed42.csv")
    sp = sp[sp["use"].astype(str).str.lower().eq("true") & sp["split"].isin(["train", "val", "test"])]
    m = pd.read_csv(ROOT / "data" / "audit" / "manifest.csv")[["sample_id", "meta.Environmental_Conditions.Lighting"]]
    d = sp.merge(m, on="sample_id")
    t = pd.crosstab(d["meta.Environmental_Conditions.Lighting"], d["label"])[["healthy", "black_rot", "esca", "leaf_blight"]]
    t.loc["train domain: sunlight + overcast"] = t.loc["Natural sunlight"] + t.loc["Overcast"]
    t = t.reset_index().rename(columns={"meta.Environmental_Conditions.Lighting": "lighting (metadata, unverified)"})
    return ("# Independent groups per lighting value\n\nOne representative per non-conflict duplicate group, all splits, from "
            "`splits/iid_group_seed42.csv` joined with metadata lighting. The lighting field failed the audit's checks.\n\n"
            + md(t) + "\n")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, text in [("errors_per_run.md", errors_per_run()), ("leaf_blight_exif_vs_conflict.md", leaf_blight_exif()),
                       ("lighting_domains.md", lighting_domains())]:
        (TABLES / name).write_text(text, encoding="utf-8")
        print(f"[extra] wrote results/tables/{name}")


if __name__ == "__main__":
    main()
