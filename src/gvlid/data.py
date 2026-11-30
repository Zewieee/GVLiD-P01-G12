"""Split loading, dataset, transforms and data loaders.

Rows come from a frozen split CSV (scripts/make_splits.py) joined with the audit manifest. Only rows with
use == True are read: one representative file per duplicate group, so copies never count twice.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .classes import CLASS_NAMES, CLASS_TO_IDX
from .utils import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test")


def _norm(name: str) -> str | None:
    s = re.sub(r"_+", "_", re.sub(r"[\s\-]+", "_", name.strip().lower()))
    return {"blackrot": "black_rot", "leafblight": "leaf_blight"}.get(s, s if s in CLASS_TO_IDX else None)


def find_class_root(root: str | Path, max_depth: int = 4) -> Path:
    """Return the folder holding the class folders (manifest rel_path is relative to it)."""
    frontier = [Path(root)]
    for _ in range(max_depth + 1):  # breadth-first, so the shallowest match wins
        deeper = []
        for folder in frontier:
            subs = sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
            if len({_norm(p.name) for p in subs} - {None}) >= 3:
                return folder
            deeper.extend(subs)
        frontier = deeper
    raise FileNotFoundError(f"No GVLiD class folders found under {root}")


def _bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def load_split(split_file: str | Path, manifest_file: str | Path) -> pd.DataFrame:
    """Rows of the split marked use == True, with manifest columns needed downstream."""
    split = pd.read_csv(split_file)
    man = pd.read_csv(manifest_file)
    split["use"] = _bool(split["use"]) if "use" in split else True
    keep = ["sha256", "exif_device", "meta.Environmental_Conditions.Lighting"]
    cols = ["sample_id"] + [c for c in keep if c in man.columns and c not in split.columns]
    df = split[split["use"] & split["split"].isin(SPLITS)].merge(man[cols], on="sample_id", how="left",
                                                                 validate="one_to_one")
    expected = df["label"].map(CLASS_TO_IDX)
    if expected.isna().any() or (expected != df["label_idx"]).any():
        raise ValueError("label_idx in the split does not follow CLASS_NAMES; regenerate nothing, investigate.")
    return df.reset_index(drop=True)


def smoke_subset(df: pd.DataFrame, sizes=(("train", 64), ("val", 32), ("test", 32))) -> pd.DataFrame:
    """Small deterministic subset with every class present in every split."""
    parts = []
    for split, n in sizes:
        d = df[df["split"] == split].sort_values("sample_id")
        per_class = max(1, n // len(CLASS_NAMES))
        parts.append(d.groupby("label", sort=False).head(per_class))
    return pd.concat(parts).reset_index(drop=True)


def build_transforms(cfg: dict, train: bool) -> T.Compose:
    size = cfg["data"]["image_size"]
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return T.Compose([T.Resize((size, size), antialias=True), T.ToTensor(), norm])
    a = cfg["augment"]
    return T.Compose([
        T.RandomResizedCrop(size, scale=tuple(a["rrc_scale"]), ratio=tuple(a["rrc_ratio"]), antialias=True),
        T.RandomHorizontalFlip(a["hflip"]),
        T.RandomRotation(a["rotation"]),
        T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]),  # no hue/saturation: lesion colour matters
        T.ToTensor(),
        norm,
    ])


class GvlidDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, image_dir: Path | None = None, class_root: Path | None = None):
        if image_dir is None and class_root is None:
            raise ValueError("give image_dir (256 px cache) or class_root (original images)")
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_dir = Path(image_dir) if image_dir else None
        self.class_root = Path(class_root) if class_root else None

    def path(self, i: int) -> Path:
        row = self.df.iloc[i]
        if self.image_dir is not None:
            return self.image_dir / f"{row['sample_id']}.jpg"
        return self.class_root / row["rel_path"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        with Image.open(self.path(i)) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.df.at[i, "label_idx"]), i


def make_loaders(cfg: dict, df: pd.DataFrame, image_dir, class_root, generator: torch.Generator,
                 batch_size: int, num_workers: int, pin_memory: bool) -> dict[str, DataLoader]:
    loaders = {}
    for split in SPLITS:
        d = df[df["split"] == split].reset_index(drop=True)
        ds = GvlidDataset(d, build_transforms(cfg, train=split == "train"), image_dir, class_root)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=split == "train", drop_last=split == "train" and len(ds) > batch_size,
            num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker, generator=generator)
    return loaders
