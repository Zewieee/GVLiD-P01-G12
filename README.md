# GVLiD: grapevine leaf disease classification (ATI Course Project 2026, Track 1)

Four-class image classification (0 healthy, 1 black rot, 2 esca, 3 leaf blight) on GVLiD, with four
baselines trained under one protocol on a free Google Colab T4: a simple CNN from scratch, ResNet-18,
MobileNetV3-Small and ConvNeXt-Tiny (ImageNet-pretrained). The code is written so the Final's IID-vs-OOD
study can reuse the same split as its control.

- Group 12, class 62FIT4ATI-CLC03, project P01 (Advanced Topics in Information Technology, Hanoi University).
- Code repository: https://github.com/Zewieee/GVLiD-P01-G12 (same content as `code/` in the submission zip).
- Report: `report/62FIT4ATI-CLC03_G12_P01_report.docx` in the submission zip (built by `scripts/make_report.py`).

## Data

- Paper: M. Gayakwad et al., "A curated dataset of 3,477 high-resolution Grapevine (Vitis vinifera) leaf
  images for automated detection of Black Rot, Esca, and Leaf Blight diseases", *Scientific Data* 13 (2026),
  doi:10.1038/s41597-026-07431-9.
- Dataset: Mendeley Data, GVLiD v5, doi:10.17632/wkymf8bhcg.5, licence CC BY 4.0.
- Copies used here: the Mendeley v5 download (`GVLiD.rar`, folder `DATASET/`) for the local audit and split,
  and the authors' GitHub mirror `https://github.com/MilindGayakwad/DNN`, cloned inside Colab by the notebook.
  All 3,477 images and `metadata.json` are byte-identical between the two copies (checked file by file with git
  blob hashes on 2026-10-23), and the notebook re-checks the cloned copy against the split
  (`make_splits.py --check`). Images are not stored in this repository.

The audit (`scripts/audit_gvlid.py`) found that the files contain many byte-identical and near-identical
copies, some under two different labels, and that `metadata.json` fails basic sanity checks. A file-level
random split would put copies of the same picture in train and test. The official split is therefore made
over duplicate groups; see `docs/decisions.md` and `data/audit/audit_report.md`.

## Repository layout

| path | content |
|---|---|
| `src/gvlid/classes.py` | the only definition of class order (`CLASS_NAMES`) |
| `src/gvlid/data.py` | split loading (`use == True` rows), transforms, data loaders |
| `src/gvlid/models.py` | `SimpleCNN` and timm builders |
| `src/gvlid/train.py` | one run: train, early stop on val macro-F1, evaluate val and test once |
| `src/gvlid/evaluate.py` | metrics, bootstrap 95% intervals, prediction CSVs |
| `src/gvlid/compute.py` | parameters, MACs, latency |
| `src/gvlid/report.py` | tables and figures from the run folders |
| `src/gvlid/analysis.py` | protocol check and evidence for questions D1-D4 |
| `scripts/audit_gvlid.py` | per-image manifest: hashes, duplicate groups, conflicts, EXIF, metadata checks |
| `scripts/make_splits.py` | frozen group split + naive comparison split; `--check` verifies a data copy |
| `scripts/make_eda.py` | part A figures and tables |
| `scripts/make_code_zip.py` | packs the code for Colab (`dist/gvlid_code.zip`) |
| `scripts/make_extra_tables.py` | errors per run and leaf blight EXIF vs conflict tables (used in the answers) |
| `scripts/make_cm_grid.py` | four confusion matrices in one figure for the slides (`results/figures/cm_grid_iid.png`) |
| `scripts/make_final_splits.py` | Final OOD splits (vineyard, lighting) + size-matched IID controls + validity report |
| `src/gvlid/final_analysis.py` | RQ1 tables and figures: ΔF1, per-class ΔF1, rankings, confusion matrices |
| `scripts/make_environment.py` | `results/environment.md` from every run's `env.json` |
| `scripts/make_submission.py` | builds and checks `<PREFIX>.zip` (slides/, code/, report/) |
| `notebooks/02_final_rq1.ipynb` | Final runs on Colab (reuses the midterm IID runs) |
| `notebooks/03_final_extensions.ipynb` | RQ2 corruptions and RQ4 masking + Grad-CAM from the IID checkpoints |
| `src/gvlid/extensions.py` | RQ2 and RQ4 code (no training) |
| `scripts/make_pareto.py` | RQ3 Pareto analysis from the T4 compute table (CPU) |
| `scripts/make_failure_audit.py` | error audit sheet + contact sheets for the manual inspection |
| `scripts/make_report.py` | builds the Final report on the course template from `results/` |
| `scripts/word_update_fields.ps1` | refreshes the report's table of contents in Word, exports a PDF, prints the body length |
| `configs/*.yaml` | every hyperparameter; each model config inherits `base.yaml` |
| `notebooks/colab_runner.ipynb` | drives everything on Colab |
| `splits/`, `data/audit/` | frozen split and audit outputs (never regenerated) |
| `results/` | generated tables, figures and prediction CSVs |
| `docs/decisions.md` | design decisions with alternatives and evidence |

## Running on Google Colab

1. On your computer: `python scripts/make_code_zip.py`, then upload `dist/gvlid_code.zip` to Google Drive
   as `MyDrive/gvlid/code.zip`. (Alternative: push the repository to GitHub and set `REPO_URL` in the notebook.)
2. Open `notebooks/colab_runner.ipynb` in Colab, *Runtime → Change runtime type → T4 GPU*.
3. First session: keep `QUICK_CHECK = True` and *Run all*. The notebook clones the data, re-runs the audit,
   checks that the data matches the frozen split, writes the part A figures, and trains one run
   (ResNet-18, seed 0).
4. Set `QUICK_CHECK = False` and *Run all* again: 4 models × 3 seeds on the group split, plus the simple CNN
   and ResNet-18 on the naive split for the leakage comparison. Finished runs are skipped after a disconnect.
5. Download `MyDrive/gvlid/outputs_<stamp>.zip` and unzip it into the project root (`results/`, `splits/`,
   `data/audit/`). A copy of the split is also kept in `MyDrive/gvlid/frozen/`; the notebook refuses to run if
   the code and Drive ever hold two different splits.

Run folders and checkpoints (`best.pt`) stay on Drive under `MyDrive/gvlid/runs/`.

## Final (RQ1: IID vs metadata-aware OOD)

1. `python scripts/make_final_splits.py` (already run; it refuses to overwrite) creates the OOD splits and the
   size-matched IID controls, and writes `results/final/ood_domains.md` (domain sizes, class mix, validity checks)
   before any training. Main OOD split: 7 held-out vineyards; secondary: lighting (see `docs/decisions.md` D-14, D-15).
2. `python scripts/make_code_zip.py`, upload `dist/gvlid_code.zip` to `MyDrive/gvlid/` (the midterm `runs/` folder
   must still be there: the 12 IID runs are reused as the control).
3. Open `notebooks/02_final_rq1.ipynb` on a T4: *Run all* with `QUICK_CHECK = True`, then with `QUICK_CHECK = False`
   (4 models × 3 seeds on `ood_vineyard_seed42` and on `iid_sizematched_vineyard_seed42`).
4. Unzip `MyDrive/gvlid/outputs_final_<stamp>.zip` into the project root, then
   `python scripts/make_environment.py` → `results/environment.md`.
5. RQ1 outputs (`python -m gvlid.final_analysis`, run by the notebook): `results/final/rq1_summary.md`
   (F1_IID, F1_OOD, ΔF1 with 95% interval, size-matched ΔF1), `rq1_per_class.md`, `rq1_ranking.md` (Kendall's tau),
   `rq1_protocol_check.md`, confusion matrices for both protocols, `failure_candidates.csv` for the manual audit.
6. Extensions: `notebooks/03_final_extensions.ipynb` on a T4 (RQ2, RQ4, RQ5 → `results/final/rq2_*`, `rq4_*`,
   `rq5_*`, `predictions_external/`); `python scripts/make_pareto.py` on any computer (RQ3 → `results/final/rq3_pareto.md`).
   RQ5 downloads the 1024 px release of Portela et al. (Zenodo 10.5281/zenodo.17343474, CC BY 4.0, 770 MB, MD5
   checked) inside Colab; only its healthy and Esca complex images are used and the images are not redistributed.
7. Report: `python scripts/make_report.py --prefix <PREFIX>` fills `docs/brief/ATI_Final_Report_Template.docx` with
   every number read from `results/`; then `powershell -File scripts/word_update_fields.ps1 -Docx report/<PREFIX>_report.docx`
   (Windows + Word) refreshes the table of contents and caption numbers and prints the body length in pages.
8. Error audit: `python scripts/make_failure_audit.py` → `results/final/failure_audit.csv` and contact sheets;
   the team fills the empty columns by looking at each image (at least 20 rows).
9. Submission: `python scripts/make_submission.py --prefix <CLASS>_G<NN>_P01 --slides <midterm.pdf> --report <report.docx>`
   builds `dist/<PREFIX>.zip` (slides/, code/, report/) and checks the course guide's rules.

## Running locally (CPU)

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
set PYTHONPATH=src                                      # Linux/macOS: export PYTHONPATH=src
# smoke test: 64/32/32 images, 1 epoch, CPU, written outside runs/
python -m gvlid.train --config configs/resnet18.yaml --split-file splits/iid_group_seed42.csv --seed 0 --data-root data/mendeley --runs-dir smoke/runs --smoke --no-pretrained
python -m gvlid.report --runs-dir smoke/runs --out smoke/results --include-smoke
```

## Protocol (same for every model)

- Labels follow `CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]`, never folder order.
- Split: `splits/iid_group_seed42.csv`, stratified 70/15/15 over duplicate groups, seed 42; groups with two
  labels are excluded (`split = conflict`); one file per group (`use == True`).
- Input 224 × 224, ImageNet normalisation, same augmentation, class-weighted cross-entropy, AdamW + cosine
  schedule, early stopping on validation macro-F1; seeds 0, 1, 2.
- The test split is predicted once per run, after training. Nothing is selected on test.
- Prediction CSV columns: `sample_id, true_label, pred_label, prob_healthy, prob_black_rot, prob_esca,
  prob_leaf_blight, domain_device, domain_lighting`. Probabilities are the raw softmax (no calibration).
  `domain_device` is the camera from EXIF (`no_exif` when absent), because `metadata.json` lists one device for
  every file; `domain_lighting` is the metadata lighting field, which failed the audit's sanity checks.

## Environment

Every run records Python, torch, torchvision, timm, CUDA, GPU and code version in `env.json` (run folders on
Drive, `MyDrive/gvlid/runs/`). Reported results (sweep of 2026-10-23, `results/analysis/protocol_check.md`):

- GPU: NVIDIA Tesla T4 (Google Colab free tier) for all 14 runs and for latency; torch 2.11.0+cu130, timm 1.0.30.
- Code version: `zip-6c21214a69` for every run (`CODE_VERSION` of the uploaded code zip).
- Seeds: split seed 42; training seeds 0, 1, 2 for each model on the group split; seed 0 on the naive split.
- Pretrained checkpoints (timm, Hugging Face hub): `resnet18.tv_in1k`, `mobilenetv3_small_100.lamb_in1k`,
  `convnext_tiny.fb_in1k`; the simple CNN is trained from scratch.
- Latency protocol: batch 1, 1×3×224×224 input already on the GPU, `eval()` + `inference_mode`, 50 warm-up and
  200 timed iterations, median of 3 repeats; throughput at batch 64 (`results/tables/compute.md`).

## Results

Main tables: `results/tables/baselines_iid.md` (mean ± sd over seeds), `runs_ci.md` (per-run 95% bootstrap
intervals), `per_class_iid.md`, `compute.md`, `leakage_comparison.md`. Evidence for D1-D4: `results/analysis/`.
Written answers: `docs/midterm_answers.md`.

## References

He et al. 2016 (ResNet); Howard et al. 2019 (MobileNetV3); Liu et al. 2022 (ConvNeXt); R. Wightman,
PyTorch Image Models (timm), https://github.com/huggingface/pytorch-image-models.
