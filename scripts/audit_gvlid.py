#!/usr/bin/env python3
"""Audit a local copy of the GVLiD grapevine-leaf dataset and write a per-image manifest.

Why this exists: the public GVLiD release contains many byte-identical copies,
near-identical images filed under two different classes, and a metadata file that
fails basic sanity checks. Every later step (EDA, splits, training, analysis) reads
the manifest written here, so these problems are handled once, explicitly.

Usage:
    python scripts/audit_gvlid.py --data-root data/GVLiD --out-dir data/audit
    python scripts/audit_gvlid.py --data-root data/DNN --metadata data/DNN/METADATA/metadata.json

--data-root may point at the folder holding the four class folders or at any parent
of it (the class folders are found automatically). Runs on CPU in a few minutes.

Outputs in --out-dir:
    manifest.csv          one row per image (ids, labels, hashes, duplicate groups, EXIF,
                          global image statistics, flattened metadata fields)
    duplicate_groups.csv  one row per duplicate group with more than one file
    audit_summary.json    key numbers for tables and slides (machine-readable)
    audit_report.md       human-readable report with warnings

Deterministic: the same files always give the same manifest, ids and group ids.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Class order is fixed by the course brief (Track 1, GVLiD): 0 Healthy, 1 Black Rot,
# 2 Esca, 3 Leaf Blight. Never derive it from folder order.
CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
STD_NAME = re.compile(r"^[a-z ]+\d+\.(jpe?g|png)$", re.IGNORECASE)


def normalize_class(name: str) -> str | None:
    """Map a folder name or label text ('Black rot', 'leaf blight', 'Leaf_Blight') to a canonical class."""
    s = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    s = re.sub(r"_+", "_", s)
    aliases = {"healthy": "healthy", "black_rot": "black_rot", "blackrot": "black_rot",
               "esca": "esca", "leaf_blight": "leaf_blight", "leafblight": "leaf_blight"}
    return aliases.get(s)


def find_class_root(root: Path, max_depth: int = 4) -> Path:
    """Return the directory whose sub-folders are the class folders."""
    candidates = []
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        known = {normalize_class(d) for d in dirnames} - {None}
        if len(known) >= 3:
            candidates.append((depth, Path(dirpath)))
    if not candidates:
        sys.exit(f"[audit] No folder under {root} contains the GVLiD class folders "
                 f"(healthy / black rot / esca / leaf blight).")
    return sorted(candidates)[0][1]


def find_metadata(class_root: Path) -> Path | None:
    for base in [class_root, class_root.parent, class_root.parent.parent]:
        hits = sorted(base.rglob("metadata*.json")) if base.exists() else []
        if hits:
            return hits[0]
    return None


def make_sample_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def phash64(gray32: np.ndarray) -> int:
    """64-bit DCT perceptual hash (DC term excluded) of a 32x32 grayscale array."""
    n = 32
    k = np.arange(n)
    basis = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))  # DCT-II rows
    basis[0] *= np.sqrt(1 / n)
    basis[1:] *= np.sqrt(2 / n)  # orthonormal scaling
    coeffs = basis @ gray32 @ basis.T
    block = coeffs[:8, :8].flatten()
    ac = block[1:]
    bits = np.concatenate([[0], (ac > np.median(ac)).astype(np.uint8)])
    return int("".join(map(str, bits)), 2)


def popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def analyse_file(args: tuple[str, str]) -> dict:
    path, rel = args
    raw = Path(path).read_bytes()
    row = {"sha256": hashlib.sha256(raw).hexdigest(), "file_size": len(raw)}
    with Image.open(io.BytesIO(raw)) as im:
        row.update(width=im.width, height=im.height, mode=im.mode, fmt=im.format)
        exif = im.getexif()
        sub = exif.get_ifd(0x8769) if exif else {}
        row["exif_n_tags"] = len(exif)
        row["exif_make"] = str(exif.get(271, "")).strip() or None
        row["exif_model"] = str(exif.get(272, "")).strip() or None
        row["exif_datetime"] = str(sub.get(36867) or exif.get(306) or "").strip() or None
        row["exif_orientation"] = exif.get(274)
        dpi = im.info.get("dpi")
        row["dpi"] = f"{round(float(dpi[0]))}x{round(float(dpi[1]))}" if dpi else None
        rgb = im.convert("RGB")
    small = np.asarray(rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32)
    gray = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    mx, mn = small.max(-1), small.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    g32 = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((32, 32), Image.BILINEAR), dtype=np.float64)
    row.update(
        mean_r=float(small[..., 0].mean()), mean_g=float(small[..., 1].mean()), mean_b=float(small[..., 2].mean()),
        std_r=float(small[..., 0].std()), std_g=float(small[..., 1].std()), std_b=float(small[..., 2].std()),
        brightness=float(gray.mean()), saturation=float(sat.mean()), sharpness=float(lap.var()),
        phash=f"{phash64(g32):016x}",
    )
    return row


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b).to_numpy().astype(float)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return float("nan")
    n = ct.sum()
    expected = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def md_table(df: pd.DataFrame) -> str:
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-dir", default=Path("data/audit"), type=Path)
    ap.add_argument("--metadata", type=Path, default=None, help="metadata.json (auto-detected if omitted)")
    ap.add_argument("--phash-threshold", type=int, default=6,
                    help="max Hamming distance (of 64 bits) for two distinct files to count as near-duplicates")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    class_root = find_class_root(args.data_root.resolve())
    print(f"[audit] class folders found in: {class_root}")
    folders = sorted(d for d in class_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    folder_map, ignored = {}, []
    for d in folders:
        c = normalize_class(d.name)
        if c:
            folder_map[d.name] = c
        else:
            ignored.append(d.name)
    if set(folder_map.values()) != set(CLASS_NAMES):
        print(f"[audit] WARNING: classes found {sorted(set(folder_map.values()))}, expected {CLASS_NAMES}")

    files = []
    for fname, cls in sorted(folder_map.items()):
        for p in sorted((class_root / fname).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                files.append((str(p), p.relative_to(class_root).as_posix(), fname, cls))
    other_files = sorted(p.relative_to(class_root).as_posix() for p in class_root.rglob("*")
                         if p.is_file() and p.suffix.lower() not in IMAGE_EXTS)
    print(f"[audit] {len(files)} image files; analysing with {args.workers} worker(s)...")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(analyse_file, [(f[0], f[1]) for f in files], chunksize=16))

    df = pd.DataFrame(rows)
    df.insert(0, "rel_path", [f[1] for f in files])
    df.insert(1, "filename", [Path(f[1]).name for f in files])
    df.insert(2, "folder", [f[2] for f in files])
    df.insert(3, "label", [f[3] for f in files])
    df.insert(4, "label_idx", df["label"].map(CLASS_TO_IDX))
    ids = df["filename"].map(make_sample_id)
    dup_ids = ids[ids.duplicated(keep=False)]
    if len(dup_ids):  # make ids unique but stable
        ids = ids.where(~ids.duplicated(keep=False), ids + "__" + df["folder"].map(make_sample_id))
    df.insert(0, "sample_id", ids)
    assert df["sample_id"].is_unique, "sample_id collision"
    df["exif_device"] = (df["exif_make"].fillna("") + " " + df["exif_model"].fillna("")).str.strip()
    df.loc[df["exif_device"] == "", "exif_device"] = "no_exif"
    df["nonstandard_filename"] = ~df["filename"].str.match(STD_NAME)

    # ---- duplicate groups: exact (same SHA-256) + near (pHash Hamming <= threshold) ----
    uniq = df.drop_duplicates("sha256")[["sha256", "phash"]].reset_index(drop=True)
    sha_index = {s: i for i, s in enumerate(uniq["sha256"])}
    hashes = np.array([int(h, 16) for h in uniq["phash"]], dtype=np.uint64)
    uf = UnionFind(len(uniq))
    near_pairs = []
    for start in range(0, len(hashes), 512):
        block = hashes[start:start + 512]
        dist = popcount64(block[:, None] ^ hashes[None, :])
        ii, jj = np.nonzero(dist <= args.phash_threshold)
        for i, j in zip(ii + start, jj):
            if i < j:
                uf.union(int(i), int(j))
                near_pairs.append((int(i), int(j), int(dist[i - start, j])))
    root_of_sha = {s: uf.find(i) for s, i in sha_index.items()}
    df["_root"] = df["sha256"].map(root_of_sha)
    order = df.sort_values("sample_id").groupby("_root", sort=False)["sample_id"].first().sort_values()
    gid = {root: f"G{k:05d}" for k, root in enumerate(order.index, start=1)}
    df["dup_group"] = df["_root"].map(gid)
    grp = df.groupby("dup_group")
    df["group_size"] = grp["sample_id"].transform("size")
    df["group_n_distinct_files"] = grp["sha256"].transform("nunique")
    labels_in_group = grp["label"].agg(lambda s: "|".join(sorted(set(s))))
    df["group_labels"] = df["dup_group"].map(labels_in_group)
    df["group_conflict"] = df["group_labels"].str.contains(r"\|")
    first_in_group = df.sort_values("sample_id").groupby("dup_group")["sample_id"].first()
    df["is_group_rep"] = df["sample_id"].isin(set(first_in_group.values))
    df["exact_dup_count"] = df.groupby("sha256")["sample_id"].transform("size")
    df = df.drop(columns="_root")

    # ---- metadata (optional) ----
    meta_path = args.metadata or find_metadata(class_root)
    meta_info = {"path": None}
    if meta_path and Path(meta_path).exists():
        recs = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if isinstance(recs, dict):
            recs = next((v for v in recs.values() if isinstance(v, list)), [recs])
        mdf = pd.DataFrame([flatten(r) for r in recs])
        mdf.columns = ["meta." + c for c in mdf.columns]
        fn_col = next((c for c in mdf.columns if c.lower().endswith("image_filename")), None)
        meta_info = {"path": str(meta_path), "n_records": len(mdf), "filename_field": fn_col}
        if fn_col:
            key = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
            mdf["_key"] = mdf[fn_col].map(key)
            df["_key"] = df["filename"].map(key)
            n_dup_keys = int(mdf["_key"].duplicated().sum())
            df = df.merge(mdf.drop_duplicates("_key"), on="_key", how="left")
            matched = df[fn_col].notna()
            meta_info.update(matched_files=int(matched.sum()), unmatched_files=int((~matched).sum()),
                             records_without_file=int((~mdf["_key"].isin(set(df["_key"]))).sum()),
                             duplicate_filename_records=n_dup_keys)
            df = df.drop(columns="_key")
            dt_col = next((c for c in df.columns if c.startswith("meta.") and "disease" in c.lower()), None)
            if dt_col:
                meta_label = df[dt_col].map(normalize_class)
                df["meta_label_agrees"] = np.where(df[dt_col].isna(), np.nan, meta_label == df["label"])
                meta_info["disease_field"] = dt_col
                meta_info["label_disagreements"] = int((df["meta_label_agrees"] == False).sum())  # noqa: E712
            hs_col = next((c for c in df.columns if c.startswith("meta.") and "health" in c.lower()), None)
            if hs_col:
                says_healthy = df[hs_col].astype(str).str.strip().str.lower().eq("healthy")
                meta_info["health_field"] = hs_col
                meta_info["health_disagreements"] = int((says_healthy != df["label"].eq("healthy"))[df[hs_col].notna()].sum())
            cat_report = {}
            for c in [c for c in df.columns if c.startswith("meta.")]:
                vals = df[c].dropna()
                if vals.empty:
                    continue
                n_unique = int(vals.astype(str).nunique())
                entry = {"n_unique": n_unique, "top": vals.astype(str).value_counts().head(6).to_dict()}
                if 2 <= n_unique <= 60 and c != dt_col:
                    entry["cramers_v_with_label"] = round(cramers_v(df.loc[vals.index, "label"], vals.astype(str)), 3)
                if "time" in c.lower():
                    t = pd.to_datetime(vals, errors="coerce", utc=True)
                    if t.notna().any():
                        entry["time_range"] = [str(vals[t.idxmin()]), str(vals[t.idxmax()])]
                        entry["n_distinct_dates"] = int(vals.astype(str).str[:10].nunique())
                cat_report[c] = entry
            meta_info["fields"] = cat_report
        else:
            meta_info["error"] = "no image_filename field found; metadata not joined"

    # ---- summaries ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "manifest.csv", index=False)

    per_class = pd.DataFrame({
        "files": df.groupby("label").size(),
        "distinct_files_sha256": df.groupby("label")["sha256"].nunique(),
        "groups_total": df.groupby("label")["dup_group"].nunique(),
        "groups_without_conflict": df[~df["group_conflict"]].groupby("label")["dup_group"].nunique(),
        "files_in_conflict_groups": df[df["group_conflict"]].groupby("label").size(),
    }).reindex(CLASS_NAMES).fillna(0).astype(int)
    per_class.loc["total"] = [len(df), df["sha256"].nunique(), df["dup_group"].nunique(),
                              df.loc[~df["group_conflict"], "dup_group"].nunique(), int(df["group_conflict"].sum())]

    groups = df.groupby("dup_group").agg(size=("sample_id", "size"), distinct_files=("sha256", "nunique"),
                                         labels=("group_labels", "first"), conflict=("group_conflict", "first"),
                                         members=("sample_id", lambda s: ";".join(sorted(s))))
    groups[groups["size"] > 1].to_csv(args.out_dir / "duplicate_groups.csv")
    conflict_pairs = Counter(groups.loc[groups["conflict"], "labels"])
    exact_groups = df.groupby("sha256").size()
    uniq_label = df.drop_duplicates("sha256").set_index("sha256")["label"]
    near_cross = sum(uniq_label.iloc[i] != uniq_label.iloc[j] for i, j, _ in near_pairs)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_root": str(class_root), "folder_to_class": folder_map, "ignored_folders": ignored,
        "non_image_files": other_files,
        "n_files": len(df), "n_distinct_sha256": int(df["sha256"].nunique()),
        "n_redundant_exact_copies": int(len(df) - df["sha256"].nunique()),
        "n_exact_duplicate_groups": int((exact_groups > 1).sum()),
        "n_files_in_exact_duplicate_groups": int(exact_groups[exact_groups > 1].sum()),
        "phash_threshold": args.phash_threshold,
        "n_near_duplicate_pairs_distinct_files": len(near_pairs),
        "n_near_duplicate_pairs_cross_class": int(near_cross),
        "n_groups": int(df["dup_group"].nunique()),
        "n_conflict_groups": int(groups["conflict"].sum()),
        "conflict_groups_by_label_set": dict(conflict_pairs),
        "n_files_in_conflict_groups": int(df["group_conflict"].sum()),
        "group_size_distribution": {int(k): int(v) for k, v in groups["size"].value_counts().sort_index().items()},
        "per_class": per_class.to_dict(orient="index"),
        "image_sizes": {f"{w}x{h}": int(n) for (w, h), n in df.groupby(["width", "height"]).size().items()},
        "image_modes": df["mode"].value_counts().to_dict(),
        "exif_orientation_values": {str(k): int(v) for k, v in df["exif_orientation"].fillna("none").value_counts().items()},
        "exif_device_by_class": pd.crosstab(df["exif_device"], df["label"]).to_dict(orient="index"),
        "dpi_by_class": pd.crosstab(df["dpi"].fillna("none"), df["label"]).to_dict(orient="index"),
        "exif_year_by_class": pd.crosstab(df["exif_datetime"].fillna("none").str[:4], df["label"]).to_dict(orient="index"),
        "nonstandard_filenames": df.loc[df["nonstandard_filename"], "rel_path"].tolist(),
        "metadata": meta_info,
    }
    stats = df.groupby("label")[["brightness", "saturation", "sharpness"]].agg(["mean", "std"]).round(3)
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    summary["image_stats_by_class"] = stats.reindex(CLASS_NAMES).to_dict(orient="index")

    warnings = []
    if summary["n_redundant_exact_copies"]:
        warnings.append(f"{summary['n_redundant_exact_copies']} of {len(df)} files "
                        f"({100 * summary['n_redundant_exact_copies'] / len(df):.1f}%) are byte-identical copies "
                        f"of another file. A file-level random split will leak copies into the test set.")
    if summary["n_conflict_groups"]:
        warnings.append(f"{summary['n_conflict_groups']} duplicate groups ({summary['n_files_in_conflict_groups']} files) "
                        f"contain the same image under different labels: {dict(conflict_pairs)}.")
    alpha_order = [folder_map[f] for f in sorted(folder_map)]  # what torchvision ImageFolder would use
    if alpha_order != CLASS_NAMES:
        warnings.append(f"Sorted folder order {sorted(folder_map)} gives classes {alpha_order}, not the brief's "
                        f"order {CLASS_NAMES}; never use torchvision ImageFolder's class_to_idx.")
    if summary["nonstandard_filenames"]:
        warnings.append(f"Files with non-standard names: {summary['nonstandard_filenames']}")
    if (df["width"] != df["width"].iloc[0]).any() or (df["height"] != df["height"].iloc[0]).any():
        warnings.append(f"Image sizes vary: {summary['image_sizes']}")
    orient = df["exif_orientation"].dropna()
    if (orient.astype(int) != 1).any():
        warnings.append("Some files carry an EXIF orientation other than 1; apply ImageOps.exif_transpose when loading.")
    devs = set(df["exif_device"]) - {"no_exif"}
    if devs:
        dev_by_class = df[df["exif_device"] != "no_exif"].groupby("label").size().to_dict()
        warnings.append(f"Camera EXIF survives only in some files ({dev_by_class}); devices seen: {sorted(devs)}. "
                        "Class-correlated acquisition traces are a shortcut risk.")
    if meta_info.get("path"):
        if meta_info.get("label_disagreements"):
            warnings.append(f"metadata {meta_info['disease_field']} disagrees with the folder label for "
                            f"{meta_info['label_disagreements']} files; never use it as a label.")
        if meta_info.get("health_disagreements"):
            warnings.append(f"metadata {meta_info['health_field']} (healthy vs diseased) disagrees with the folder "
                            f"label for {meta_info['health_disagreements']} files.")
        constant = {c: next(iter(e["top"])) for c, e in meta_info.get("fields", {}).items()
                    if e["n_unique"] == 1 and len(df) > 100}
        if constant:
            warnings.append(f"metadata fields with one value for every file: {constant}.")
        for c, e in meta_info.get("fields", {}).items():
            if e.get("n_distinct_dates") == 1:
                warnings.append(f"metadata field {c}: every timestamp falls on one date "
                                f"({e['time_range'][0]} to {e['time_range'][1]}).")
        if meta_info.get("unmatched_files") or meta_info.get("records_without_file"):
            warnings.append(f"metadata join: {meta_info.get('unmatched_files')} files without a record, "
                            f"{meta_info.get('records_without_file')} records without a file.")
    else:
        warnings.append("No metadata.json found; metadata columns are absent from the manifest.")
    summary["warnings"] = warnings
    (args.out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # ---- markdown report ----
    rep = ["# GVLiD data audit\n", f"Generated {summary['generated_utc']} from `{class_root}`.\n",
           "## Warnings\n"] + [f"- {w}" for w in warnings] + [
        "\n## Files and independent groups per class\n",
        "A *group* joins byte-identical files and near-identical images "
        f"(pHash Hamming distance <= {args.phash_threshold}). Groups, not files, are the unit for splitting.\n",
        md_table(per_class.reset_index().rename(columns={"index": "class"})),
        "\n## Duplicates\n",
        f"- Distinct files (SHA-256): {summary['n_distinct_sha256']} of {len(df)}; "
        f"redundant copies: {summary['n_redundant_exact_copies']}",
        f"- Exact-duplicate groups: {summary['n_exact_duplicate_groups']} "
        f"({summary['n_files_in_exact_duplicate_groups']} files)",
        f"- Near-duplicate pairs among distinct files: {summary['n_near_duplicate_pairs_distinct_files']} "
        f"({summary['n_near_duplicate_pairs_cross_class']} across classes)",
        f"- Group size distribution (size: count): {summary['group_size_distribution']}",
        f"- Conflicting-label groups: {summary['n_conflict_groups']} {dict(conflict_pairs)}",
        "\n## Acquisition traces by class\n",
        "EXIF camera:\n", md_table(pd.crosstab(df["exif_device"], df["label"]).reindex(columns=CLASS_NAMES, fill_value=0).reset_index()),
        "\nDPI field:\n", md_table(pd.crosstab(df["dpi"].fillna("none"), df["label"]).reindex(columns=CLASS_NAMES, fill_value=0).reset_index()),
        "\nGlobal image statistics (256 px copy):\n", md_table(stats.reindex(CLASS_NAMES).reset_index()),
    ]
    if meta_info.get("fields"):
        rep += ["\n## Metadata checks\n",
                f"Source `{meta_info['path']}`: {meta_info['n_records']} records, matched {meta_info.get('matched_files')} files.\n",
                "| field | distinct values | Cramér's V with class | most common |", "|---|---|---|---|"]
        for c, e in meta_info["fields"].items():
            top = ", ".join(f"{k} ({v})" for k, v in list(e["top"].items())[:3])
            rep.append(f"| {c} | {e['n_unique']} | {e.get('cramers_v_with_label', '')} | {top} |")
    rep += ["\n## Files\n", "- `manifest.csv`: one row per image", "- `duplicate_groups.csv`: groups with more than one file",
            "- `audit_summary.json`: numbers above, machine-readable"]
    (args.out_dir / "audit_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    print(per_class.to_string())
    print("\n".join(f"[audit] WARNING: {w}" for w in warnings))
    print(f"[audit] wrote {args.out_dir}/manifest.csv, duplicate_groups.csv, audit_summary.json, audit_report.md")


if __name__ == "__main__":
    main()
