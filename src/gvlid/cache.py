"""Resize every manifest image once (1080 px -> 256 px) to <out>/<sample_id>.jpg.

    python -m gvlid.cache --manifest data/audit/manifest.csv --data-root /content/data --out /content/cache256

Decoding 1080 px JPEGs every epoch is the main bottleneck on Colab's two vCPUs; the cache removes it.
Training then crops/resizes to 224 px. Existing files are kept, so re-running is cheap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from .data import find_class_root


def _resize(job: tuple[str, str, int]) -> bool:
    src, dst, size = job
    if Path(dst).exists():
        return False
    with Image.open(src) as im:
        im.convert("RGB").resize((size, size), Image.BICUBIC).save(dst, quality=95)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    root = find_class_root(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(root / r), str(args.out / f"{s}.jpg"), args.size) for s, r in zip(man["sample_id"], man["rel_path"])]
    missing = [j[0] for j in jobs if not Path(j[0]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest files missing under {root}, e.g. {missing[:3]}")
    with ProcessPoolExecutor(args.workers) as ex:
        written = sum(ex.map(_resize, jobs, chunksize=32))
    print(f"[cache] {written} written, {len(jobs) - written} already present, in {args.out}")


if __name__ == "__main__":
    main()
