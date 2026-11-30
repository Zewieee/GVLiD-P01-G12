"""Prepare the manual error audit (brief: at least 20 manually inspected failure cases) from the prediction files.

    python scripts/make_failure_audit.py --data-root data/mendeley/DATASET

Reads results/predictions/<split>/<model>_seed<k>_test.csv for the IID split and, when present, the OOD split.
Writes
  results/final/failure_audit.csv          one row per misclassified test image and protocol, with empty columns
                                           for the team to fill by looking at the image (never filled by code)
  results/final/figures/failure_sheet_<protocol>_<n>.png   numbered contact sheets of the same images
Rows the team has already filled are kept when the script is run again (matched on protocol + sample_id).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["framing (close-up / canopy)", "hand_visible", "sky_visible", "soil_visible", "lesion_visible",
        "blur_or_glare", "likely_cause", "shortcut_example (yes/no)", "note", "checked_by", "reviewed_by"]
PROTOCOLS = {"IID": "iid_group_seed42", "OOD": "ood_vineyard_seed42"}


def collect(split: str) -> pd.DataFrame:
    files = sorted((ROOT / "results/predictions" / split).glob("*_test.csv"))
    rows = []
    for f in files:
        model, seed = f.stem.rsplit("_", 2)[0], int(f.stem.rsplit("_", 2)[1][4:])
        d = pd.read_csv(f)
        d["prob_pred"] = [r[f"prob_{r['pred_label']}"] for _, r in d.iterrows()]
        d["prob_true"] = [r[f"prob_{r['true_label']}"] for _, r in d.iterrows()]
        e = d[d["true_label"] != d["pred_label"]].assign(model=model, seed=seed)
        rows.append(e)
    if not rows:
        return pd.DataFrame()
    e = pd.concat(rows)
    n_runs = len(files)
    g = (e.groupby("sample_id")
         .agg(true_label=("true_label", "first"),
              predicted_as=("pred_label", lambda x: "; ".join(f"{k} x{v}" for k, v in x.value_counts().items())),
              runs_wrong=("model", "size"),
              models_wrong=("model", lambda x: ", ".join(sorted(set(x)))),
              mean_prob_pred=("prob_pred", "mean"), mean_prob_true=("prob_true", "mean"),
              domain_device=("domain_device", "first"), domain_lighting=("domain_lighting", "first"))
         .reset_index())
    g["runs_total"] = n_runs
    return g.sort_values(["runs_wrong", "mean_prob_pred"], ascending=False)


def sheet(rows: pd.DataFrame, img_path, title: str, path: Path, ncols: int = 5) -> None:
    n = len(rows)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
        with Image.open(img_path(r)) as im:
            ax.imshow(im.convert("RGB").resize((300, 300)))
        ax.set_title(f"#{r['audit_id']} {r['sample_id']}\ntrue {r['true_label']} | wrong {r['runs_wrong']}/{r['runs_total']}\n"
                     f"{r['predicted_as']}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/mendeley/DATASET")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/audit/manifest.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/final")
    args = ap.parse_args()
    man = pd.read_csv(args.manifest, low_memory=False)[["sample_id", "rel_path", "meta.Location.Vineyard"]]
    parts = []
    for prot, split in PROTOCOLS.items():
        g = collect(split)
        if not g.empty:
            parts.append(g.assign(protocol=prot, split=split))
            print(f"[audit] {prot}: {len(g)} distinct misclassified test images over {g['runs_total'].iloc[0]} runs")
        else:
            print(f"[audit] {prot}: no prediction files under results/predictions/{split} yet")
    audit = pd.concat(parts).merge(man, on="sample_id", how="left").rename(columns={"meta.Location.Vineyard": "vineyard"})
    audit = audit.reset_index(drop=True)
    audit.insert(0, "audit_id", range(1, len(audit) + 1))
    for t in TAGS:
        audit[t] = ""
    out_csv = args.out / "failure_audit.csv"
    if out_csv.exists():  # keep what the team already wrote
        old = pd.read_csv(out_csv, dtype=str).fillna("")
        old = old.set_index(["protocol", "sample_id"])[TAGS]
        key = list(zip(audit["protocol"], audit["sample_id"]))
        for t in TAGS:
            audit[t] = [old.at[k, t] if k in old.index else "" for k in key]
        audit["audit_id"] = range(1, len(audit) + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)
    audit.to_csv(out_csv, index=False, encoding="utf-8-sig")
    img = lambda r: args.data_root / r["rel_path"]
    for prot in audit["protocol"].unique():
        a = audit[audit["protocol"] == prot]
        for k in range(0, len(a), 20):
            sheet(a.iloc[k:k + 20], img, f"{prot} test errors {k + 1}-{min(k + 20, len(a))} (look at each image, fill failure_audit.csv)",
                  args.out / "figures" / f"failure_sheet_{prot}_{k // 20 + 1}.png")
    filled = (audit["checked_by"].astype(str).str.strip() != "").sum()
    print(f"[audit] {len(audit)} rows in {out_csv}; {filled} already checked by the team (brief: at least 20)")


if __name__ == "__main__":
    main()
