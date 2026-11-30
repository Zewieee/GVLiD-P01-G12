"""Evidence for midterm questions D1-D4, computed only from run folders, the manifest and the split.

    python -m gvlid.analysis --runs-dir runs --compute runs/compute_t4.csv --image-dir /content/cache256 --out results/analysis
    (locally: --data-root data/DNN instead of --image-dir; CPU is fine, it only runs inference)

Writes results/analysis/*.md|csv|png:
  protocol_check.md   do the runs follow the protocol? (pretrained, 224 px, GPU, seeds, epochs)
  d1_ranking.md       macro-F1 ranking with intervals and a paired bootstrap for the top two models
  d2_tradeoff.md      Pareto set and the pre-declared trade-off criterion
  d3_confusions.md    top confused pairs; errors_<true>_as_<pred>.png galleries; conflict-set diagnostic
  d4_*.md             EXIF slices, occlusion test, global-statistics probe; manual tag template + sheet
  d1_d4_draft.md      draft answers with the numbers above (to be rewritten in the student's words)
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
import torch
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .classes import CLASS_NAMES, CLASS_TO_IDX
from .data import GvlidDataset, build_transforms, find_class_root
from .evaluate import macro_f1, predict, stratified_bootstrap_ci
from .models import build_model
from .report import load_runs, md, order_models

LABELS = list(range(len(CLASS_NAMES)))
EXPECTED = {"image_size": 224, "gpu": True}


def bool_col(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def paired_bootstrap_diff(y, pa, pb, n_boot=2000, seed=0):
    """Macro-F1(a) - macro-F1(b) on the same images, resampled within each class."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    by_class = [np.flatnonzero(y == k) for k in LABELS]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in by_class if len(ix)])
        diffs[b] = macro_f1(y[idx], pa[idx]) - macro_f1(y[idx], pb[idx])
    return float(macro_f1(y, pa) - macro_f1(y, pb)), *map(float, np.quantile(diffs, [0.025, 0.975]))


def read_preds(run_dir: Path, split: str = "test") -> pd.DataFrame:
    p = pd.read_csv(run_dir / f"predictions_{split}.csv")
    p["y"] = p["true_label"].map(CLASS_TO_IDX)
    p["yhat"] = p["pred_label"].map(CLASS_TO_IDX)
    return p


def protocol_check(runs: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows, warnings = [], []
    for _, r in runs.iterrows():
        d = Path(r["dir"])
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        env = json.loads((d / "env.json").read_text())
        rows.append({"split": r["split_name"], "model": r["model"], "seed": r["seed"],
                     "pretrained": cfg["model"].get("pretrained", False),
                     "image_size": cfg["data"]["image_size"], "epochs (max/run)": f"{cfg['train']['epochs']}/{r['epochs_run']}",
                     "best epoch": r["best_epoch"], "device": env.get("gpu", "cpu"), "timm": env.get("timm"),
                     "git": env.get("git_commit")})
    t = pd.DataFrame(rows)
    for _, r in t.iterrows():
        tag = f"{r['split']} / {r['model']} seed {r['seed']}"
        if r["image_size"] != EXPECTED["image_size"]:
            warnings.append(f"{tag}: image size {r['image_size']}, protocol says 224.")
        if r["model"] != "simple_cnn" and not r["pretrained"]:
            warnings.append(f"{tag}: trained WITHOUT pretrained weights; the brief requires ImageNet weights.")
        if r["device"] == "cpu":
            warnings.append(f"{tag}: trained on CPU, not the T4; training times are not comparable.")
        mx, run = map(int, r["epochs (max/run)"].split("/"))
        if r["best epoch"] == run and run == mx:
            warnings.append(f"{tag}: best epoch is the last allowed epoch; it may be undertrained.")
    seeds = t[t["split"] == t["split"].mode().iloc[0]].groupby("model")["seed"].nunique()
    if seeds.min() < 3:
        warnings.append(f"seeds per model: {seeds.to_dict()}; the plan is 3 seeds per model (mean ± sd).")
    if t["git"].nunique() > 1:
        warnings.append(f"runs come from different code versions: {sorted(t['git'].dropna().unique())}.")
    return t, warnings


def load_model(run_dir: Path, device) -> torch.nn.Module | None:
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        return None
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(state["config"]["model"], pretrained=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


class Masked(torch.utils.data.Dataset):
    """Wrap a dataset and zero (= ImageNet mean after normalisation) the centre or the border."""

    def __init__(self, base, mode: str, area: float = 0.5):
        self.base, self.mode = base, mode
        self.frac = area ** 0.5

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y, j = self.base[i]
        h, w = x.shape[1:]
        sh, sw = int(round(h * self.frac)), int(round(w * self.frac))
        t, l = (h - sh) // 2, (w - sw) // 2
        if self.mode == "centre_masked":
            x = x.clone()
            x[:, t:t + sh, l:l + sw] = 0
        elif self.mode == "border_masked":
            keep = x[:, t:t + sh, l:l + sw].clone()
            x = torch.zeros_like(x)
            x[:, t:t + sh, l:l + sw] = keep
        return x, y, j


def gallery(rows: pd.DataFrame, img_root_fn, title: str, path: Path, ncols: int = 4) -> None:
    n = len(rows)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, rows.iterrows()):
        with Image.open(img_root_fn(r)) as im:
            ax.imshow(im.convert("RGB").resize((200, 200)))
        ax.set_title(r["caption"], fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="D1-D4 evidence")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--compute", type=Path, default=None)
    ap.add_argument("--split-file", type=Path, default=Path("splits/iid_group_seed42.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("data/audit/manifest.csv"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image-dir", type=Path)
    src.add_argument("--data-root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))

    runs_all = load_runs(args.runs_dir)
    if runs_all["smoke"].any():
        raise SystemExit("[analysis] smoke-test runs present in --runs-dir; they are not results.")
    main_split = args.split_file.stem
    runs = runs_all[runs_all["split_name"] == main_split]
    models = order_models(runs["model"].unique())
    man = pd.read_csv(args.manifest)
    split = pd.read_csv(args.split_file)
    split["use"] = bool_col(split["use"])
    class_root = None if args.image_dir else find_class_root(args.data_root)
    img_path = (lambda r: args.image_dir / f"{r['sample_id']}.jpg") if args.image_dir else \
               (lambda r: class_root / r["rel_path"])
    meta = man.set_index("sample_id")

    # ---------------- protocol check ----------------
    pt, warn = protocol_check(runs_all)
    provisional = bool(warn)
    (out / "protocol_check.md").write_text(
        "# Protocol check of the runs\n\n" + md(pt) + "\n\n" +
        ("## Deviations\n\n" + "\n".join(f"- {w}" for w in warn) + "\n\nResults below are provisional until "
         "these runs are redone with the protocol.\n" if warn else "All runs follow the protocol.\n"), encoding="utf-8")
    banner = "**PROVISIONAL: the runs deviate from the protocol (see protocol_check.md).**\n\n" if provisional else ""

    # ---------------- D1 ----------------
    rank = runs.groupby("model").agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                                     accuracy_mean=("accuracy", "mean"), seeds=("seed", "nunique"))
    ci_lo, ci_hi = [], []
    for m in rank.index:
        cis = runs.loc[runs["model"] == m, "macro_f1_ci95"].dropna().tolist()
        ci_lo.append(np.mean([c[0] for c in cis]) if cis else np.nan)
        ci_hi.append(np.mean([c[1] for c in cis]) if cis else np.nan)
    rank["ci_low"], rank["ci_high"] = ci_lo, ci_hi
    rank["mean 95% CI (per-run, averaged)"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(ci_lo, ci_hi)]
    rank = rank.sort_values("macro_f1_mean", ascending=False).round(3)
    d1 = [f"# D1: which model performs best on `{main_split}`?\n",
          banner + md(rank.drop(columns=["ci_low", "ci_high"]).rename_axis("model")), ""]
    if len(rank) >= 2:
        a, b = rank.index[:2]
        diffs = []
        for s in sorted(set(runs.loc[runs.model == a, "seed"]) & set(runs.loc[runs.model == b, "seed"])):
            pa = read_preds(Path(runs[(runs.model == a) & (runs.seed == s)]["dir"].iloc[0]))
            pb = read_preds(Path(runs[(runs.model == b) & (runs.seed == s)]["dir"].iloc[0]))
            assert (pa["sample_id"].to_numpy() == pb["sample_id"].to_numpy()).all()
            d, lo, hi = paired_bootstrap_diff(pa["y"], pa["yhat"], pb["yhat"])
            diffs.append({"seed": s, "macro-F1 difference": round(d, 3), "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                          "resolved": "yes" if lo > 0 or hi < 0 else "no (interval contains 0)"})
        d1 += [f"Paired bootstrap, {a} minus {b} (same test images, resampled within class):\n",
               md(pd.DataFrame(diffs)) if diffs else "(no common seeds)", ""]
    (out / "d1_ranking.md").write_text("\n".join(d1) + "\n", encoding="utf-8")

    # ---------------- D2 ----------------
    d2 = ["# D2: performance-compute trade-off\n", banner]
    d2_summary = "no compute CSV yet: run `python -m gvlid.compute` on the T4"
    if args.compute and args.compute.exists():
        comp = pd.read_csv(args.compute).set_index("model")
        t = rank.join(comp, how="inner")
        cost = "latency_ms_bs1_fp32_median" if "latency_ms_bs1_fp32_median" in t else "GMACs"
        t = t.sort_values(cost)
        best_so_far, pareto = -1.0, []
        for m, r in t.iterrows():
            if r["macro_f1_mean"] > best_so_far:
                pareto.append(m)
                best_so_far = r["macro_f1_mean"]
        best = rank.index[0]
        lo_best = float(rank.loc[best, "ci_low"])
        ok = t[t["macro_f1_mean"] >= lo_best]
        choice = ok.index[0] if not ok.empty else best
        d2_summary = (f"Pareto-efficient: {', '.join(pareto)}; by the declared criterion the choice is {choice} "
                      f"({t.loc[choice, cost]:.3g} {'ms' if 'latency' in cost else 'GMACs'}, macro-F1 "
                      f"{t.loc[choice, 'macro_f1_mean']:.3f})")
        dev = comp["device"].iloc[0] if "device" in comp else "unknown"
        d2 += [md(t[["macro_f1_mean", "params_M", "GMACs", cost]].rename_axis("model")), "",
               f"Pareto-efficient (no other model is at least as accurate and cheaper, cost = {cost}): {', '.join(pareto)}.",
               f"Criterion (declare it in docs/decisions.md before looking): cheapest model whose mean macro-F1 is at least "
               f"the lower 95% bound of the best model ({best}, {lo_best:.3f}) -> **{choice}**.",
               f"Latency device: {dev}." + (" Not a T4: re-measure on Colab before reporting latency." if dev == "cpu" else "")]
    else:
        d2.append("No compute CSV given; run `python -m gvlid.compute` on the T4.")
    (out / "d2_tradeoff.md").write_text("\n".join(d2) + "\n", encoding="utf-8")

    # ---------------- D3 ----------------
    pairs = []
    for m in models:
        cm = np.sum(np.stack(runs.loc[runs["model"] == m, "confusion"].to_list()), axis=0).astype(float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        for i in LABELS:
            for j in LABELS:
                if i != j:
                    pairs.append({"model": m, "true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j],
                                  "count": int(cm[i, j]), "rate": norm[i, j]})
    pairs = pd.DataFrame(pairs)
    top = (pairs.groupby(["true", "predicted"]).agg(mean_rate=("rate", "mean"), total_count=("count", "sum"),
                                                     models=("rate", lambda r: int((r > 0).sum())))
           .sort_values("mean_rate", ascending=False).head(5).round(3).reset_index())
    d3 = ["# D3: most frequent confusions (row-normalised rate averaged over models)\n", banner, md(top), ""]
    first = runs.sort_values("seed").groupby("model").head(1).set_index("model")
    preds = {m: read_preds(Path(first.loc[m, "dir"])) for m in models}
    stacked = pd.concat([p.assign(model=m) for m, p in preds.items()])
    for _, t in top.head(3).iterrows():
        e = stacked[(stacked["true_label"] == t["true"]) & (stacked["pred_label"] == t["predicted"])]
        if e.empty:
            continue
        g = (e.groupby("sample_id").agg(n_models=("model", "nunique"), p_pred=(f"prob_{t['predicted']}", "mean"))
             .sort_values(["n_models", "p_pred"], ascending=False).head(8).reset_index())
        g["rel_path"] = g["sample_id"].map(meta["rel_path"])
        g["caption"] = [f"{s}\nwrong in {n}/{len(models)} models\np({t['predicted']})={p:.2f} | {meta.loc[s, 'exif_device']}"
                        for s, n, p in zip(g["sample_id"], g["n_models"], g["p_pred"])]
        name = f"errors_{t['true']}_as_{t['predicted']}.png"
        gallery(g, img_path, f"{t['true']} predicted as {t['predicted']} (first seed of each model)", out / name)
        d3.append(f"- Gallery: `{name}` ({len(g)} images, most models wrong first).")
    # conflict-set diagnostic
    conf = split[split["split"] == "conflict"].merge(man[["sample_id", "group_labels"]], on="sample_id")
    conf = conf[bool_col(conf["is_group_rep"])].copy()
    rows = []
    if len(conf):
        conf["label_idx"] = conf["label"].map(CLASS_TO_IDX)
        ds = GvlidDataset(conf.reset_index(drop=True), build_transforms(yaml.safe_load(
            (Path(first.iloc[0]["dir"]) / "config.yaml").read_text()), train=False), args.image_dir, class_root)
        loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
        for m in models:
            model = load_model(Path(first.loc[m, "dir"]), device)
            if model is None:
                continue
            logits, _, idx = predict(model, loader, device, amp=False)
            pr = pd.Series([CLASS_NAMES[k] for k in logits.argmax(1).numpy()], index=idx)
            for labels, g in ds.df.groupby("group_labels"):
                counts = pr.loc[g.index].value_counts()
                rows.append({"model": m, "labels in group": labels, "groups": len(g),
                             **{f"pred {c}": int(counts.get(c, 0)) for c in CLASS_NAMES}})
    d3 += ["", "## Conflict set (same image filed under two labels; never used for training or test)\n",
           md(pd.DataFrame(rows)) if rows else "No checkpoints (best.pt) found; copy them from Drive to run this.",
           "\nHow the models split these images between the two folder labels shows how ambiguous the pair is in the data itself."]
    (out / "d3_confusions.md").write_text("\n".join(d3) + "\n", encoding="utf-8")

    # ---------------- D4 ----------------
    # (a) EXIF slices
    sl = []
    for m, p in preds.items():
        p = p.copy()
        p["correct"] = p["y"] == p["yhat"]
        for (c, dev), g in p.groupby(["true_label", "domain_device"]):
            sl.append({"model": m, "class": c, "EXIF camera": dev, "n": len(g), "recall": round(g["correct"].mean(), 3)})
    sl = pd.DataFrame(sl)
    mixed = sl.groupby("class")["EXIF camera"].nunique()
    sl_mixed = sl[sl["class"].isin(mixed[mixed > 1].index)]
    (out / "d4_exif_slices.md").write_text(
        "# D4 (a): recall by EXIF camera within classes that have more than one camera group\n\n" + banner +
        md(sl_mixed) + "\n\nOnly black rot and leaf blight files carry phone EXIF, so compare within those classes; "
        "small groups make single differences noisy.\n", encoding="utf-8")
    # (b) occlusion test
    occ = []
    test_df = split[(split["split"] == "test") & split["use"]].merge(man[["sample_id"]], on="sample_id").reset_index(drop=True)
    for m in models:
        model = load_model(Path(first.loc[m, "dir"]), device)
        if model is None:
            continue
        cfg = yaml.safe_load((Path(first.loc[m, "dir"]) / "config.yaml").read_text())
        base = GvlidDataset(test_df, build_transforms(cfg, train=False), args.image_dir, class_root)
        row = {"model": m}
        for mode in ["original", "centre_masked", "border_masked"]:
            ds = base if mode == "original" else Masked(base, mode)
            logits, y, _ = predict(model, torch.utils.data.DataLoader(ds, batch_size=32), device, amp=False)
            yhat = logits.argmax(1).numpy()
            lo, hi = stratified_bootstrap_ci(y, yhat, macro_f1, 1000)
            top_cls = np.bincount(yhat, minlength=len(CLASS_NAMES))
            row[f"{mode} macro-F1"] = f"{macro_f1(y, yhat):.3f} [{lo:.3f}, {hi:.3f}]"
            row[f"{mode} most predicted"] = f"{CLASS_NAMES[top_cls.argmax()]} ({top_cls.max() / len(yhat):.0%})"
        occ.append(row)
    (out / "d4_occlusion.md").write_text(
        "# D4 (b): occlusion test (first seed of each model, test split)\n\n" + banner +
        (md(pd.DataFrame(occ)) if occ else "No checkpoints found.") +
        "\n\nBoth masks hide 50% of the image area, filled with the ImageNet mean colour. centre_masked hides the centre "
        "(where the leaf usually is) and keeps the surroundings; border_masked keeps only the centre. Chance macro-F1 = 0.25.\n\n"
        "How to read it: compare the two drops. If hiding the centre costs little while hiding the surroundings costs a "
        "lot, the model leans on context (hands, framing, background). If hiding the centre collapses performance, the "
        "model needs the central region. A large flat patch is itself an unusual input, which is why the most-predicted "
        "class is shown: a collapse to one class says the mask confuses the model, not which cue it uses. Leaves are not "
        "always centred, so this test is coarse.\n", encoding="utf-8")
    # (c) global-statistics probe
    feats = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "brightness", "saturation"]
    d = split[split["use"] & split["split"].isin(["train", "test"])].merge(man[["sample_id"] + feats + ["sharpness"]], on="sample_id")
    d["log_sharpness"] = np.log(d["sharpness"])
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    probe = []
    for name, cols in [("all global statistics", feats + ["log_sharpness"]), ("sharpness only", ["log_sharpness"]),
                       ("brightness only", ["brightness"])]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(tr[cols], tr["label_idx"])
        yhat = clf.predict(te[cols])
        lo, hi = stratified_bootstrap_ci(te["label_idx"].to_numpy(), yhat, macro_f1, 1000)
        probe.append({"features": name, "test macro-F1": f"{macro_f1(te['label_idx'], yhat):.3f} [{lo:.3f}, {hi:.3f}]",
                      "accuracy": round(accuracy_score(te["label_idx"], yhat), 3)})
    (out / "d4_probe.md").write_text(
        "# D4 (c): class predicted from whole-image statistics only (no lesion shape)\n\n" + md(pd.DataFrame(probe)) +
        "\n\nLogistic regression on the official train split, scored on test. Colour partly reflects symptoms; "
        "sharpness and brightness are acquisition properties.\n", encoding="utf-8")
    # (d) manual tag template and sheet
    wrong = stacked[stacked["y"] != stacked["yhat"]].groupby("sample_id").agg(models_wrong=("model", "nunique")).reset_index()
    wrong = wrong[wrong["models_wrong"] >= max(1, (len(models) + 1) // 2)]          # wrong in at least half the models
    wrong = wrong.sort_values(["models_wrong", "sample_id"], ascending=[False, True]).head(60)
    right_pool = test_df[~test_df["sample_id"].isin(stacked.loc[stacked["y"] != stacked["yhat"], "sample_id"])]
    right = right_pool.sample(min(len(wrong), len(right_pool)), random_state=0)[["sample_id"]].assign(models_wrong=0)
    tags = pd.concat([wrong, right]).merge(test_df[["sample_id", "label", "rel_path"]], on="sample_id")
    tags = tags.sort_values(["models_wrong", "sample_id"], ascending=[False, True]).reset_index(drop=True)
    for c in ["hand_visible", "framing", "sky_visible", "soil_visible", "grey_board", "blur", "note"]:
        tags[c] = ""
    tags["tag_source"] = "student"
    tags.drop(columns="rel_path").to_csv(out / "manual_tags_template.csv", index=False)
    sheet = tags.head(48).copy()
    sheet["caption"] = [f"{s}\n{lab} | wrong in {w}" for s, lab, w in zip(sheet["sample_id"], sheet["label"], sheet["models_wrong"])]
    gallery(sheet, img_path, "Images to tag (first 48 rows of manual_tags_template.csv)", out / "tagging_sheet.png", ncols=8)

    # ---------------- draft answers ----------------
    best = rank.index[0]
    second = rank.index[1] if len(rank) > 1 else None
    pair_txt = ""
    if second is not None and diffs:
        dd = diffs[0]
        pair_txt = (f" Versus {second}: difference {dd['macro-F1 difference']:+.3f}, 95% CI {dd['95% CI']} "
                    f"({'resolved' if dd['resolved'] == 'yes' else 'not resolved'}).")
    conf_txt = ""
    if rows:
        cr = pd.DataFrame(rows)
        el = cr[cr["labels in group"] == "esca|leaf_blight"]
        if not el.empty:
            conf_txt = " On the 178 esca|leaf_blight conflict images: " + "; ".join(
                f"{r['model']} predicts esca {r['pred esca']} / leaf_blight {r['pred leaf_blight']}" for _, r in el.iterrows()) + "."
    occ_txt = ""
    if occ:
        ob = next((o for o in occ if o["model"] == best), occ[0])
        occ_txt = (f" Occlusion ({ob['model']}): original {ob['original macro-F1']}, centre hidden "
                   f"{ob['centre_masked macro-F1']} (mostly {ob['centre_masked most predicted']}), surroundings hidden "
                   f"{ob['border_masked macro-F1']}.")
    draft = [
        "# Draft answers D1-D4 (rewrite in your own words; every number links to a file)\n", banner,
        f"**D1.** Highest mean test macro-F1: {best} ({rank.loc[best, 'macro_f1_mean']:.3f}, "
        f"{int(rank.loc[best, 'seeds'])} seed(s)).{pair_txt} Source: `d1_ranking.md`.",
        f"**D2.** {d2_summary}. Source: `d2_tradeoff.md`.",
        f"**D3.** Most frequent confusion: {top.iloc[0]['true']} -> {top.iloc[0]['predicted']} "
        f"(mean rate {top.iloc[0]['mean_rate']:.2f} across models).{conf_txt} Source: `d3_confusions.md` and the galleries.",
        f"**D4.** Whole-image statistics alone reach macro-F1 {probe[0]['test macro-F1']} (sharpness alone "
        f"{probe[1]['test macro-F1']}).{occ_txt} Add the manual tags once filled in. Use 'suggests', not 'proves'. "
        "Sources: `d4_probe.md`, `d4_occlusion.md`, `d4_exif_slices.md`.",
    ]
    (out / "d1_d4_draft.md").write_text("\n\n".join(draft) + "\n", encoding="utf-8")
    print("\n".join(f"[analysis] WARNING: {w}" for w in warn))
    print(f"[analysis] wrote {out}")


if __name__ == "__main__":
    main()
