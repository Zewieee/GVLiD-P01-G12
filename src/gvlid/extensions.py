"""Final extensions on the frozen IID test set, using the saved checkpoints (no training).

    python -m gvlid.extensions --runs-dir /content/drive/MyDrive/gvlid/runs --image-dir /content/cache256 --out results/final

RQ2 corruption robustness: three corruptions x three severities, applied to the test images before the usual
    eval transform (resize to 224, ImageNet normalisation). Relative drop = (F1_clean - F1_corrupt) / F1_clean.
    - brightness_contrast: brightness and contrast both scaled by 0.8 / 0.6 / 0.4 (training jitter covers 0.8-1.2)
    - gaussian_blur: Gaussian blur radius 1 / 2 / 4 px on the 256 px image
    - jpeg: JPEG re-compression at quality 30 / 15 / 5
RQ4 quantitative attribution: a vegetation mask (excess-green index 2g - r - b, Otsu threshold, closing, holes filled
    so lesions inside a leaf count as leaf) splits each image into plant and non-plant pixels.
    - masking: macro-F1 and true-class probability with the non-plant pixels set to the ImageNet mean
      ("background removed") and with the plant pixels set to it ("plant removed");
    - Grad-CAM for the true class at the last convolutional stage: share of the CAM inside the plant mask, compared
      with the share of the image the mask covers (ratio > 1 = attention concentrated on plant pixels).
The mask finds green vegetation, not the one diseased leaf, and misses brown or yellow leaf areas outside the filled
outline; `rq4_mask_examples.png` shows what it covers so the team can judge it.
RQ5 external validation (--external-dir): the Portuguese dataset of Portela et al. (Zenodo 10.5281/zenodo.17343474,
    CC BY 4.0) shares two labels with GVLiD, healthy and Esca complex; its other classes (downy mildew, powdery mildew,
    erineum mite) are biologically different diseases and are left out. Each 4-class model is applied unchanged; the
    shared-label decision compares p(healthy) with p(esca) only. Reported: binary macro-F1 on the external images and
    on the healthy + esca images of the GVLiD IID test set with the same rule (in-domain reference), their
    difference, recall per class, and how often the unrestricted 4-class prediction is black rot or leaf blight.

Writes rq2_corruption.{csv,md}, rq4_masking.{csv,md}, rq4_gradcam.{csv,md} and figures/rq2_corruption.png,
figures/rq4_mask_examples.png, figures/rq4_gradcam_examples.png under --out. Smoke runs are refused unless
--include-smoke is given.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage

from .classes import CLASS_NAMES
from .data import IMAGENET_MEAN, IMAGENET_STD, find_class_root, load_split
from .models import build_model
from .report import load_runs, md, order_models

K = len(CLASS_NAMES)
CORRUPTIONS = {
    "brightness_contrast": [0.8, 0.6, 0.4],
    "gaussian_blur": [1, 2, 4],
    "jpeg": [30, 15, 5],
}
MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def corrupt(img: Image.Image, kind: str, level) -> Image.Image:
    if kind == "clean":
        return img
    if kind == "brightness_contrast":
        return ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(level)).enhance(level)
    if kind == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=level))
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


def plant_mask(img: Image.Image) -> np.ndarray:
    """Boolean HxW mask of vegetation pixels (excess green, Otsu threshold, closing, holes filled)."""
    a = np.asarray(img, dtype=np.float32)
    s = a.sum(axis=2) + 1e-6
    r, g, b = a[..., 0] / s, a[..., 1] / s, a[..., 2] / s
    exg = 2 * g - r - b
    hist, edges = np.histogram(exg, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    thr = centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)]
    m = exg > thr
    m = ndimage.binary_closing(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    return m


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - MEAN) / STD


def load_model(run_dir: Path, device) -> torch.nn.Module | None:
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        return None
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(state["config"]["model"], pretrained=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


def target_layer(model: torch.nn.Module, name: str) -> torch.nn.Module:
    """Last convolutional stage used for Grad-CAM."""
    if name == "simple_cnn":
        return model.features
    if name == "resnet18":
        return model.layer4
    if name == "convnext_tiny":
        return model.stages[-1]
    if name == "mobilenetv3_small":
        return model.blocks[-1]
    raise ValueError(f"no Grad-CAM layer defined for {name}")


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    d = cm.sum(0) + cm.sum(1)
    return float(np.divide(2 * tp, d, out=np.zeros(K), where=d > 0).mean())


@torch.no_grad()
def batched_probs(model, xs: list[torch.Tensor], device, bs: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(xs), bs):
        x = torch.stack(xs[i:i + bs]).to(device)
        out.append(torch.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(out)


def gradcam(model, layer, x: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    acts, grads = {}, {}

    def keep(module, inputs, out):  # a tensor hook avoids module backward hooks, which clash with in-place ReLUs
        acts["a"] = out
        out.register_hook(lambda g: grads.__setitem__("g", g))

    h = layer.register_forward_hook(keep)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            logits.gather(1, cls.view(-1, 1)).sum().backward()
    finally:
        h.remove()
    a, g = acts["a"], grads["g"]
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
    cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    return cam.detach()


def pm(v) -> str:
    v = pd.Series(v).dropna()
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else (f"{v.iloc[0]:.3f}" if len(v) else "")


def main() -> None:
    ap = argparse.ArgumentParser(description="RQ2 corruption robustness and RQ4 masking / Grad-CAM on the IID test set.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--split", default="iid_group_seed42")
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image-dir", type=Path, help="256 px cache from gvlid.cache")
    src.add_argument("--data-root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--skip-rq2", action="store_true")
    ap.add_argument("--skip-rq4", action="store_true")
    ap.add_argument("--max-images", type=int, default=0, help="limit test images (code checks only)")
    ap.add_argument("--external-dir", type=Path, default=None,
                    help="RQ5: folder of the Portuguese dataset (class folders named with 'health' and 'esca')")
    ap.add_argument("--external-max", type=int, default=0, help="limit external images per class (code checks only)")
    ap.add_argument("--include-smoke", action="store_true")
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    runs = runs[runs["split_name"] == args.split]
    runs = runs[[(Path(d) / "best.pt").exists() for d in runs["dir"]]]
    if runs.empty:
        raise SystemExit(f"[ext] no finished runs with best.pt for {args.split} under {args.runs_dir}")
    if runs["smoke"].any() and not args.include_smoke:
        raise SystemExit("[ext] smoke-test runs found; they are not results. Use --include-smoke with a separate --out.")
    banner = "**SMOKE TEST OUTPUT: checks the code only, these are not results.**\n\n" if runs["smoke"].any() else ""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    split_file = Path("splits") / f"{args.split}.csv"
    df = load_split(split_file, args.manifest)
    test = df[df["split"] == "test"].sort_values("sample_id").reset_index(drop=True)
    if args.max_images:
        test = test.groupby("label", group_keys=False).head(max(1, args.max_images // K)).reset_index(drop=True)
    class_root = None if args.image_dir else find_class_root(args.data_root)
    path = (lambda r: args.image_dir / f"{r['sample_id']}.jpg") if args.image_dir else (lambda r: class_root / r["rel_path"])
    images = []
    for _, r in test.iterrows():
        with Image.open(path(r)) as im:
            im = im.convert("RGB")
            images.append(im.resize((256, 256), Image.BILINEAR) if not args.image_dir else im.copy())
    y = test["label_idx"].to_numpy()
    print(f"[ext] {len(runs)} checkpoints, {len(images)} test images, device {device}")
    models_order = order_models(runs["model"].unique())

    # ---- RQ2: corruption robustness ----
    if not args.skip_rq2:
        conds = [("clean", 0, None)] + [(k, s + 1, lv) for k, lvs in CORRUPTIONS.items() for s, lv in enumerate(lvs)]
        inputs = {(k, s): [to_tensor(corrupt(im, k, lv), args.image_size) for im in images] for k, s, lv in conds}
        rows = []
        for _, r in runs.iterrows():
            model = load_model(Path(r["dir"]), device)
            for (k, s), xs in inputs.items():
                p = batched_probs(model, xs, device).argmax(1)
                rows.append({"model": r["model"], "seed": r["seed"], "corruption": k, "severity": s,
                             "macro_f1": macro_f1(y, p), "accuracy": float((p == y).mean())})
            del model
        res = pd.DataFrame(rows)
        clean = res[res["corruption"] == "clean"].set_index(["model", "seed"])["macro_f1"]
        res["relative_drop"] = [(clean[(m, s)] - f) / clean[(m, s)] if clean[(m, s)] > 0 else np.nan
                                for m, s, f in zip(res["model"], res["seed"], res["macro_f1"])]
        res.to_csv(args.out / "rq2_corruption.csv", index=False)
        table = []
        for m in models_order:
            row = {"model": m, "clean macro-F1": pm(res[(res["model"] == m) & (res["corruption"] == "clean")]["macro_f1"])}
            for k in CORRUPTIONS:
                for s in (1, 2, 3):
                    sel = res[(res["model"] == m) & (res["corruption"] == k) & (res["severity"] == s)]
                    row[f"{k} s{s}"] = pm(sel["relative_drop"])
            table.append(row)
        levels = "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in CORRUPTIONS.items())
        (args.out / "rq2_corruption.md").write_text(
            f"# RQ2: relative macro-F1 drop under corruption (mean ± sd over seeds)\n\n{banner}" + md(pd.DataFrame(table)) +
            f"\n\nRelative drop = (F1_clean - F1_corrupt) / F1_clean on the IID test set ({len(images)} images). "
            f"Severity levels 1 / 2 / 3: {levels} (brightness/contrast factor, blur radius in px at 256 px, JPEG quality).\n",
            encoding="utf-8")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        styles = ["-o", "--s", "-.^", ":D"]
        for ax, k in zip(axes, CORRUPTIONS):
            for st, m in zip(styles, models_order):
                g = res[(res["model"] == m) & res["corruption"].isin(["clean", k])].groupby("severity")["macro_f1"].mean()
                ax.plot(g.index, g.values, st, color="black", mfc="white", label=m, markersize=5)
            ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
            ax.set_title(k.replace("_", " "))
            ax.set_xlabel("severity")
        axes[0].set_ylabel("test macro-F1 (mean over seeds)")
        axes[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "rq2_corruption.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print((args.out / "rq2_corruption.md").read_text(encoding="utf-8"))

    # ---- RQ4: plant / non-plant masking and Grad-CAM ----
    if not args.skip_rq4:
        resized = [im.resize((args.image_size, args.image_size), Image.BILINEAR) for im in images]
        masks = [plant_mask(im) for im in resized]
        mt = [torch.from_numpy(m).float() for m in masks]
        clean_x = [to_tensor(im, args.image_size) for im in resized]
        bg_removed = [x * m for x, m in zip(clean_x, mt)]        # 0 after normalisation = ImageNet mean colour
        plant_removed = [x * (1 - m) for x, m in zip(clean_x, mt)]
        area = np.array([m.mean() for m in masks])
        rows, cam_rows, cam_examples = [], [], {}
        for _, r in runs.iterrows():
            model = load_model(Path(r["dir"]), device)
            for cond, xs in [("clean", clean_x), ("background removed", bg_removed), ("plant removed", plant_removed)]:
                pr = batched_probs(model, xs, device)
                rows.append({"model": r["model"], "seed": r["seed"], "condition": cond,
                             "macro_f1": macro_f1(y, pr.argmax(1)), "p_true": float(pr[np.arange(len(y)), y].mean())})
            layer = target_layer(model, r["model"])
            inside = []
            for i in range(0, len(clean_x), 16):
                x = torch.stack(clean_x[i:i + 16]).to(device).requires_grad_(True)
                cam = gradcam(model, layer, x, torch.as_tensor(y[i:i + 16], device=device)).cpu().numpy()
                for j, c in enumerate(cam):
                    tot = c.sum()
                    inside.append(float((c * masks[i + j]).sum() / tot) if tot > 0 else np.nan)
                    if r["model"] == "resnet18" and r["seed"] == runs[runs["model"] == "resnet18"]["seed"].min() and i + j < 8:
                        cam_examples[i + j] = c
            inside = np.array(inside)
            for c in range(K):
                sel = y == c
                cam_rows.append({"model": r["model"], "seed": r["seed"], "class": CLASS_NAMES[c],
                                 "cam_in_plant": float(np.nanmean(inside[sel])), "plant_area": float(area[sel].mean())})
            del model
        mk = pd.DataFrame(rows)
        mk.to_csv(args.out / "rq4_masking.csv", index=False)
        cams = pd.DataFrame(cam_rows)
        cams["ratio"] = cams["cam_in_plant"] / cams["plant_area"]
        cams.to_csv(args.out / "rq4_gradcam.csv", index=False)
        t = []
        for m in models_order:
            row = {"model": m}
            for cond in ["clean", "background removed", "plant removed"]:
                sel = mk[(mk["model"] == m) & (mk["condition"] == cond)]
                row[f"F1 {cond}"] = pm(sel["macro_f1"])
                row[f"p(true) {cond}"] = pm(sel["p_true"])
            t.append(row)
        area_by_class = ", ".join(f"{c} {area[y == i].mean():.2f}" for i, c in enumerate(CLASS_NAMES))
        (args.out / "rq4_masking.md").write_text(
            f"# RQ4: masking plant vs non-plant pixels (mean ± sd over seeds)\n\n{banner}" + md(pd.DataFrame(t)) +
            f"\n\nIID test set, {len(images)} images. p(true) = mean softmax probability of the true class. Removed pixels "
            f"are set to the ImageNet mean colour. Share of the image covered by the vegetation mask, by class: {area_by_class}. "
            "If 'plant removed' keeps a high F1, the non-plant pixels (hand, soil, sky, framing) carry class information.\n",
            encoding="utf-8")
        g = cams.groupby(["model", "class"])[["cam_in_plant", "plant_area", "ratio"]].mean().round(3).reset_index()
        g["model"] = pd.Categorical(g["model"], models_order)
        (args.out / "rq4_gradcam.md").write_text(
            f"# RQ4: share of Grad-CAM inside the vegetation mask (true class, mean over seeds)\n\n{banner}" +
            md(g.sort_values(["model", "class"])) +
            "\n\nratio = share of CAM inside the mask / share of the image covered by the mask; 1 means the CAM is spread "
            "like the mask area, above 1 means it concentrates on plant pixels.\n", encoding="utf-8")
        # mask examples (first two images of each class) and Grad-CAM examples
        pick = [i for c in range(K) for i in np.flatnonzero(y == c)[:2]]
        fig, axes = plt.subplots(2, len(pick), figsize=(1.9 * len(pick), 4))
        for col, i in enumerate(pick):
            axes[0, col].imshow(resized[i])
            axes[1, col].imshow(np.asarray(resized[i]) * masks[i][..., None])
            axes[0, col].set_title(f"{CLASS_NAMES[y[i]]}\n{test.loc[i, 'sample_id']}", fontsize=6)
            axes[1, col].set_title(f"mask {area[i]:.0%}", fontsize=6)
            for a in axes[:, col]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(figs / "rq4_mask_examples.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        if cam_examples:
            idx = sorted(cam_examples)
            fig, axes = plt.subplots(1, len(idx), figsize=(1.9 * len(idx), 2.2))
            for a, i in zip(np.atleast_1d(axes), idx):
                a.imshow(resized[i])
                a.imshow(cam_examples[i], cmap="gray", alpha=0.5)
                a.contour(masks[i], levels=[0.5], colors="white", linewidths=0.5)
                a.set_title(f"{CLASS_NAMES[y[i]]}", fontsize=6)
                a.axis("off")
            fig.suptitle("ResNet-18 Grad-CAM (true class); white line = vegetation mask", fontsize=8)
            fig.tight_layout()
            fig.savefig(figs / "rq4_gradcam_examples.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
        print((args.out / "rq4_masking.md").read_text(encoding="utf-8"))
        print((args.out / "rq4_gradcam.md").read_text(encoding="utf-8"))

    # ---- RQ5: external validation on the shared labels healthy / esca ----
    if args.external_dir is not None:
        rq5(args, runs, models_order, test, images, y, device, banner, figs)
    print(f"[ext] wrote to {args.out}")


def external_files(root: Path, per_class: int = 0) -> pd.DataFrame:
    """Healthy and esca images of the external dataset, found by folder name (other classes are skipped)."""
    rows = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"} or f.name.startswith("."):
            continue
        parts = [p.lower() for p in f.relative_to(root).parts[:-1]]
        label = "healthy" if any("health" in p for p in parts) else "esca" if any("esca" in p for p in parts) else None
        if label:
            rows.append({"sample_id": f.relative_to(root).as_posix(), "true_label": label, "path": f})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"[ext] no healthy/esca images found under {root}")
    if per_class:
        df = df.groupby("true_label", group_keys=False).head(per_class)
    return df.reset_index(drop=True)


def binary_scores(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Shared-label task: healthy (0) vs esca (2), deciding with p(healthy) vs p(esca) only."""
    h, e = CLASS_NAMES.index("healthy"), CLASS_NAMES.index("esca")
    pred = np.where(probs[:, e] > probs[:, h], e, h)
    out = {}
    f1s = []
    for c in (h, e):
        tp = int(((pred == c) & (y_true == c)).sum())
        fp = int(((pred == c) & (y_true != c)).sum())
        fn = int(((pred != c) & (y_true == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        out[f"recall_{CLASS_NAMES[c]}"] = tp / max(1, int((y_true == c).sum()))
    out["binary_macro_f1"] = float(np.mean(f1s))
    out["off_task_4class"] = float(np.isin(probs.argmax(1), [CLASS_NAMES.index("black_rot"), CLASS_NAMES.index("leaf_blight")]).mean())
    return out


def rq5(args, runs, models_order, test, images, y, device, banner, figs) -> None:
    ext = external_files(args.external_dir, args.external_max)
    print(f"[ext] RQ5: {len(ext)} external images ({ext['true_label'].value_counts().to_dict()})")
    ext_x = []
    for p in ext["path"]:
        with Image.open(p) as im:
            ext_x.append(to_tensor(im.convert("RGB").resize((256, 256), Image.BICUBIC), args.image_size))
    y_ext = ext["true_label"].map(CLASS_NAMES.index).to_numpy()
    keep = np.isin(y, [CLASS_NAMES.index("healthy"), CLASS_NAMES.index("esca")])
    in_x = [to_tensor(im, args.image_size) for im, k in zip(images, keep) if k]
    y_in = y[keep]
    pred_dir = args.out / "predictions_external"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in runs.iterrows():
        model = load_model(Path(r["dir"]), device)
        p_ext = batched_probs(model, ext_x, device)
        p_in = batched_probs(model, in_x, device)
        a, b = binary_scores(y_in, p_in), binary_scores(y_ext, p_ext)
        rows.append({"model": r["model"], "seed": r["seed"], "F1_GVLiD": a["binary_macro_f1"], "F1_external": b["binary_macro_f1"],
                     "recall_healthy_ext": b["recall_healthy"], "recall_esca_ext": b["recall_esca"],
                     "off_task_ext": b["off_task_4class"], "off_task_GVLiD": a["off_task_4class"]})
        d = pd.DataFrame({"sample_id": ext["sample_id"], "true_label": ext["true_label"],
                          "pred_label": [CLASS_NAMES[i] for i in p_ext.argmax(1)]})
        for k, c in enumerate(CLASS_NAMES):
            d[f"prob_{c}"] = p_ext[:, k]
        d["domain_device"], d["domain_lighting"] = "external_portugal_smartphone", "unknown"
        d.to_csv(pred_dir / f"{r['model']}_seed{r['seed']}_external.csv", index=False)
        del model
    res = pd.DataFrame(rows)
    res["dF1"] = res["F1_GVLiD"] - res["F1_external"]
    res.to_csv(args.out / "rq5_external.csv", index=False)
    t = []
    for m in models_order:
        s = res[res["model"] == m]
        t.append({"model": m, "binary F1 GVLiD (h vs e)": pm(s["F1_GVLiD"]), "binary F1 external": pm(s["F1_external"]),
                  "ΔF1 (GVLiD - external)": pm(s["dF1"]), "recall healthy ext": pm(s["recall_healthy_ext"]),
                  "recall esca ext": pm(s["recall_esca_ext"]), "4-class pred = black rot / leaf blight (ext)": pm(s["off_task_ext"])})
    n_ext = ext["true_label"].value_counts()
    (args.out / "rq5_external.md").write_text(
        f"# RQ5: external validation on the shared labels healthy vs esca (mean ± sd over seeds)\n\n{banner}" + md(pd.DataFrame(t)) +
        f"\n\nExternal set: Portela et al., Zenodo 10.5281/zenodo.17343474 (CC BY 4.0), 1024 px release; healthy "
        f"{n_ext.get('healthy', 0)}, esca {n_ext.get('esca', 0)} images. In-domain reference: the healthy + esca images of the "
        f"GVLiD IID test set ({int(keep.sum())} images). Models are the 4-class IID checkpoints, unchanged; the binary decision "
        "compares p(healthy) and p(esca) only. The last column is the share of external images whose 4-class prediction is a "
        "disease absent from the external label set. Downy mildew, powdery mildew and erineum mite images are not used.\n",
        encoding="utf-8")
    print((args.out / "rq5_external.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
