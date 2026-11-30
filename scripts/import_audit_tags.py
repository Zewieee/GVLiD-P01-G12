"""Copy the team's manual tags from the audit page export into results/final/failure_audit.csv.

    python scripts/import_audit_tags.py <export dir>

<export dir> holds one JSON file per tagged image, as written by the "GVLiD Error Audit" artifact's database
(collection `tags`, document id `<protocol>-<sample_id>`, e.g. `tags/OOD-leaf_blight005.json`). Only the tag
columns are filled; the columns produced by code (labels, predictions, counts) are never changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results/final/failure_audit.csv"


def main(src: Path) -> None:
    audit = pd.read_csv(CSV, dtype=str).fillna("")
    files = sorted(src.rglob("*.json"))
    n = 0
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        t = doc.get("data", doc)
        if "checked_by" not in t:
            continue
        key = f.stem
        prot, sample = key.split("-", 1)
        m = (audit["protocol"] == prot) & (audit["sample_id"] == sample)
        if m.sum() != 1:
            print(f"[audit] skip {key}: not in the audit sheet")
            continue
        seen = set(t.get("seen", []))
        audit.loc[m, "framing (close-up / canopy)"] = t.get("framing", "")
        audit.loc[m, "hand_visible"] = "yes" if "hand" in seen else "no"
        audit.loc[m, "sky_visible"] = "yes" if "sky" in seen else "no"
        audit.loc[m, "soil_visible"] = "yes" if "soil" in seen else "no"
        audit.loc[m, "blur_or_glare"] = "yes" if "blur" in seen else "no"
        audit.loc[m, "lesion_visible"] = t.get("lesion", "")
        audit.loc[m, "likely_cause"] = t.get("cause", "")
        audit.loc[m, "shortcut_example (yes/no)"] = t.get("shortcut", "")
        audit.loc[m, "note"] = t.get("note", "")
        audit.loc[m, "checked_by"] = t.get("checked_by", "")
        n += 1
    audit.to_csv(CSV, index=False, encoding="utf-8-sig")
    done = (audit["checked_by"].str.strip() != "").sum()
    print(f"[audit] imported {n} tagged images; {done} of {len(audit)} rows checked (brief: at least 20)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
