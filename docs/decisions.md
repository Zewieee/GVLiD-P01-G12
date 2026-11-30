# Design decisions

One entry per non-obvious choice: decision, alternatives, evidence, consequence. Every number below comes from
files produced by code: `data/audit/audit_summary.json`, `data/audit/audit_report.md`,
`splits/splits_summary_seed42.md` and `results/tables/*.md` (audit run on 2026-10-23, Mendeley v5 copy).

## D-01 Class order defined once

- Decision: `CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]` in `src/gvlid/classes.py`, the
  brief's labels 0-3. Folder names are normalised and mapped to it.
- Alternatives: `torchvision.datasets.ImageFolder`; the `metadata.json` field `Disease_Type`.
- Evidence: alphabetical folder order gives black_rot, esca, healthy, leaf_blight (black rot = 0, healthy = 2);
  `Disease_Type` disagrees with the folder label for 1,344 of 3,477 files.
- Consequence: the `prob_*` columns of the prediction CSV follow the brief's order; `load_split` raises an error if
  `label_idx` ever disagrees with `CLASS_NAMES`.

## D-02 Split over duplicate groups, not files

- Decision: stratified 70/15/15 split over duplicate groups (byte-identical files joined with near-identical
  images, perceptual-hash distance ≤ 6), seed 42. All files of a group go to the same split.
- Alternatives: file-level stratified split (the literal reading of the brief).
- Evidence: only 2,409 of 3,477 files are distinct; 1,068 (30.7%) are byte-identical copies, forming 2,226 groups
  in total. On a file-level split with the same seed, 35.6% of test files have an identical copy with the same
  label in train (black rot 100%, leaf blight 64.4%).
- Consequence: test scores measure generalisation to unseen pictures, not memorisation. The naive split is kept
  only for the leakage comparison and is never used to choose anything.

## D-03 Groups with two labels are excluded from train/val/test

- Decision: groups whose copies carry different labels get `split = conflict` and are kept as a diagnostic set.
- Alternatives: keep one label by majority vote; keep both copies.
- Evidence: 182 groups (572 files) hold the same picture under two labels: esca|leaf_blight 178,
  black_rot|esca 2, black_rot|leaf_blight 1, esca|healthy 1 (`results/figures/eda_conflict_pairs.png`).
- Consequence: no contradictory ground truth in training or evaluation; the conflict set is used in the error
  analysis (D3) to show where the label itself is uncertain, mostly between esca and leaf blight.

## D-04 One file per group (`use == True`)

- Decision: train and evaluate on one representative file per group.
- Alternatives: keep all copies.
- Evidence: black rot has 808 files but 99 distinct images; leaf blight 672 files, 331 distinct.
- Consequence: copies do not silently weight black rot about 8× in training or count several times in test
  metrics. Imbalance is handled explicitly (D-05).

## D-05 Class-weighted cross-entropy

- Decision: weights `w_c = N / (K * n_c)` from the training rows, saved in each run's `class_weights.json`.
- Alternatives: class-balanced sampler (not combined with weights); no correction.
- Evidence: training rows healthy 762, black_rot 68, esca 495, leaf_blight 105. The imbalance is 11.4× by
  independent groups, against 1.65× by raw file counts.
- Consequence: macro-F1 is the main metric; the same weighting rule is used for every model.

## D-06 Model selection on validation macro-F1; test read once

- Decision: early stopping and best-epoch choice on validation macro-F1; test predicted once after training.
- Alternatives: fixed epoch count; selection on validation loss.
- Evidence: course rule (no test-set tuning). The test set has 307 images, of which only 14 black rot and
  23 leaf blight, so one image moves per-class recall by 4 to 7 points.
- Consequence: differences between models are judged with stratified bootstrap 95% intervals and 3 seeds
  (mean ± sd); overlapping intervals are reported as unresolved.

## D-07 Same protocol for all models

- Decision: same split rows, 224 px input, augmentation, loss, early-stopping rule and seeds (0, 1, 2). Only
  learning rate, weight decay, epoch budget and warm-up differ between pretrained models (AdamW 3e-4, 30 epochs,
  patience 7) and the scratch CNN (AdamW 1e-3, 60 epochs, patience 12), fixed in the configs before any result.
- Consequence: the comparison isolates the architecture.

## D-08 Augmentation without hue/saturation jitter

- Decision: random resized crop (scale 0.6-1.0), horizontal flip, rotation ±15°, brightness/contrast 0.2.
- Alternatives: stronger colour jitter, RandAugment.
- Evidence: lesion colour (yellow, red-brown, black) carries diagnostic information.
- Consequence: colour is preserved; colour-based shortcuts also stay visible to the analysis (D4).

## D-09 Checkpoints

- Decision: `resnet18.tv_in1k` (original torchvision ImageNet-1k weights), `mobilenetv3_small_100.lamb_in1k`,
  `convnext_tiny.fb_in1k`, all from timm 1.0.30 / Hugging Face hub; ConvNeXt-Tiny is the modern model, DeiT-Tiny
  is an optional fifth config.
- Alternatives: `resnet18.a1_in1k` (stronger timm recipe); ViT-Tiny (ImageNet-21k pretraining).
- Consequence: fidelity to the original papers and ImageNet-1k pretraining for all models; recorded in each run.

## D-10 Split created locally once, data on Colab cloned from the mirror

- Decision: the audit and split were created on 2026-10-23 from the Mendeley v5 download and committed
  (`data/audit/`, `splits/`). Colab clones the authors' GitHub mirror instead of uploading the 870 MB archive to
  Drive. Every Colab session re-runs the audit on its copy and checks it against the split
  (`make_splits.py --check`); nothing is ever re-split.
- Evidence: the two copies are byte-identical (3,477 of 3,477 images and `metadata.json` have the same git blob
  hash), so the same `rel_path` and `sample_id` values point at the same pictures.
- Consequence: the split is reproducible from the committed CSV; the Final reuses it unchanged as the IID control.

## D-11 Metadata used only descriptively

- Decision: `metadata.json` fields are used for EDA and for the required `domain_lighting` column, always marked as
  unverified. `domain_device` comes from the EXIF camera tag (`no_exif` when absent).
- Evidence: `Device_Name` is "Redmi Note 10 5G" for every file although the paper describes two phones; every
  `Time_of_Capture` falls on 2023-06-15; `Disease_Type` contradicts the folders for 1,344 files. EXIF, in
  contrast, shows two real cameras only in black rot (776 files) and leaf blight (308 files).
- Consequence: no labels or shortcut claims rest on metadata alone. A device-based OOD split for the Final is not
  possible with this metadata; raise this with the instructor before the midterm.

## D-13 Trade-off criterion for D2, fixed before the runs

- Decision: "the cheapest model (median batch-1 latency on the T4) whose mean test macro-F1 is at least the lower
  95% bound of the best model". The rule is implemented in `src/gvlid/analysis.py`, which existed before any
  training run, so it was not chosen after seeing the plot.
- Alternatives: cost measured in GMACs or parameters; a weighted score.
- Consequence: the D2 answer follows mechanically from `results/analysis/d2_tradeoff.md`; the Pareto front by
  GMACs is reported next to it because the two cost measures disagree for MobileNetV3-Small.

## D-12 Shortcut lead from global image statistics

- Observation (not a decision): a logistic regression on global image statistics alone (brightness, sharpness,
  colour means and standard deviations), with the same split, reaches test macro-F1 0.665 (95% CI 0.592-0.739);
  colour statistics alone reach 0.645, sharpness alone 0.410, brightness alone 0.302; chance is 0.25
  (`results/tables/shortcut_probe.md`).
- Caveat: colour statistics also reflect symptoms (red-brown lesions), so only the sharpness and brightness rows
  are clean acquisition evidence.
- Consequence: part of the class signal is available without lesion shape. This is the starting point for
  question D4 and is compared with the CNN results after the Colab runs.

## D-14 Final OOD split: held-out vineyards (main), lighting (secondary)

- Decision: the main RQ1 split holds out 7 of the 28 metadata vineyards (Vineyard_2, 3, 11, 12, 16, 18, 24; drawn with
  seed 42, first draw with at least 20 test images of every class). Train and validation come from the other 21
  vineyards (validation = 15/85 of that domain, stratified). The lighting split from the midterm proposal
  (test = "Partly cloudy") is kept as a secondary analysis. Both reuse the 2,044 independent images of the IID split;
  a duplicate group takes the metadata of its representative. Script: `scripts/make_final_splits.py`; report:
  `results/final/ood_domains.md`.
- Alternatives: lighting as the main split (shares all 28 vineyards between train and test, so it cannot rule out
  location leakage, which the brief asks for); device (one value in the metadata); EXIF camera (only black rot and
  leaf blight have EXIF, so the domain would equal the class); lighting and vineyard both disjoint (171 test images,
  12 black rot).
- Evidence: vineyard split test set 526 images (263 / 24 / 203 / 36), no shared vineyard, no duplicate group or
  identical file across splits.
- Caveat: copies of one photo carry different lighting values in 370 of 447 duplicate groups (82.8%) and different
  vineyards in 444 of 447 (99.3%); brightness does not differ between lighting values (Kruskal-Wallis p = 0.554).
  The metadata probably does not describe the images, so both OOD splits are close to random group splits. This is
  reported as a finding, and a small ΔF1 is read as evidence about the metadata, not about robustness.
- To confirm with the instructor: the midterm slides proposed lighting.

## D-15 Size-matched IID control and unchanged training protocol

- Decision: for each OOD split, an IID control (`iid_sizematched_<variable>_seed42.csv`) keeps the frozen IID
  validation and test sets and trains on a stratified subset of the IID training set with the same size as the OOD
  training set (1,250 for vineyard, 1,123 for lighting). ΔF1 is reported both against the full IID runs (as the brief
  defines it) and against this control, so a drop caused by fewer training images is not read as domain shift.
- Protocol: configs and training code are unchanged since the midterm (`src/gvlid/{train,data,models,evaluate,utils,
  classes,cache}.py` and `configs/*.yaml` are byte-identical to `dist/gvlid_code.zip`, CODE_VERSION e44a82c28a);
  `gvlid.final_analysis` checks that every Final run has the same config blocks as the IID run of its model.

## D-16 Extensions chosen for the Final

- Decision: after RQ1, run RQ2 (corruption robustness: brightness/contrast 0.8/0.6/0.4, Gaussian blur radius 1/2/4 px,
  JPEG quality 30/15/5 on the IID test set), RQ3 (Pareto analysis from the T4 compute table, no GPU) and RQ4
  (quantitative masking of plant vs non-plant pixels with an excess-green vegetation mask, plus the share of Grad-CAM
  inside that mask). RQ5 is added after the instructor said that more research questions earn more credit:
  external validation on Portela et al. (Zenodo 10.5281/zenodo.17343474, CC BY 4.0, 1024 px release), restricted to
  the two shared labels healthy (1,122 images) and Esca complex (1,000); downy mildew, powdery mildew and erineum
  mite are different diseases and are not mapped to GVLiD classes (brief warning). The 4-class checkpoints are
  applied unchanged and the binary decision compares p(healthy) and p(esca).
- Why: all of them reuse the 12 midterm checkpoints (no training); RQ4 tests the shortcut question directly, which matters
  because the metadata OOD split is likely close to random; RQ5 gives the only real acquisition shift in the study
  (another country, cultivars, phones and vineyards).
- Caveats: the vegetation mask finds green vegetation, not the single diseased leaf, and can drop brown lesion areas
  at leaf edges (`results/final/figures/rq4_mask_examples.png`); brightness/contrast level 0.8 lies inside the
  training augmentation range, so only levels 0.6 and 0.4 are outside it.
