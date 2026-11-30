"""Build the Final submission zip in the structure required by the course submission guide.

    python scripts/make_submission.py --prefix 62FIT4ATI-CLC02_G05_P01 \
        --slides slides_v2/GVLiD-midterm-deck-final.pdf --report report/62FIT4ATI-CLC02_G05_P01_report.docx

Creates dist/<PREFIX>.zip with exactly one root folder <PREFIX>/ holding slides/, code/ and report/.
Never packs the raw images, checkpoints, caches, virtual environments, .git or secrets, and stops when a
check of the guide fails (name, required files, size). Run it last, after the report is final.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^(61FIT3AIN-TUT0[12]|66FIT3AIN-TT0[23]|62FIT4ATI-CLC0[23])_G\d{2}_P0[1-4]$")
CODE_ITEMS = ["README.md", "requirements.txt", "requirements-colab.txt", "notebooks", "src", "configs", "splits",
              "scripts", "data/audit", "docs/decisions.md", "results/tables", "results/figures", "results/predictions",
              "results/analysis", "results/final", "results/final_lighting", "results/environment.md",
              "results/environment.csv"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".git", ".venv", "venv", "env", ".idea",
              ".vscode", "__MACOSX"}
SKIP_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".h5", ".pyc", ".zip", ".env"}
REQUIRED_CODE = ["README.md", "requirements.txt", "notebooks", "configs", "splits", "results/predictions",
                 "results/environment.md"]
LIMIT_MB = 50


def code_files() -> list[Path]:
    out = []
    for item in CODE_ITEMS:
        p = ROOT / item
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in sorted(p.rglob("*")) if f.is_file() and not SKIP_PARTS & set(f.relative_to(ROOT).parts)
                    and f.suffix.lower() not in SKIP_SUFFIXES and f.name not in {".DS_Store", ".env"}]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build <PREFIX>.zip for the Final submission.")
    ap.add_argument("--prefix", required=True, help="e.g. 62FIT4ATI-CLC02_G05_P01")
    ap.add_argument("--slides", type=Path, required=True, help="midterm slides PDF, exactly as presented")
    ap.add_argument("--report", type=Path, help="report .docx on the course template")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    args = ap.parse_args()

    errors = []
    if not NAME_RE.match(args.prefix):
        errors.append(f"prefix {args.prefix!r} does not follow <CLASS>_G<NN>_P<NN> with a listed class code")
    if args.slides.suffix.lower() != ".pdf" or not args.slides.exists():
        errors.append(f"slides must be an existing PDF: {args.slides}")
    if args.report is None or not args.report.exists() or args.report.suffix.lower() != ".docx":
        errors.append("report .docx missing (the guide requires the Word file, not a PDF)")
    missing = [r for r in REQUIRED_CODE if not (ROOT / r).exists()]
    if missing:
        errors.append(f"code/ is missing {missing}")
    if errors:
        sys.exit("[submission] not built:\n- " + "\n- ".join(errors))

    p = args.prefix
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dst = args.out_dir / f"{p}.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.slides, f"{p}/slides/{p}_midterm_slides.pdf")
        z.write(args.report, f"{p}/report/{p}_report.docx")
        for f in code_files():
            z.write(f, f"{p}/code/{f.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(dst) as z:
        names = z.namelist()
    roots = {n.split("/")[0] for n in names}
    size_mb = dst.stat().st_size / 2**20
    bad = [n for n in names if SKIP_PARTS & set(n.split("/")) or Path(n).suffix.lower() in SKIP_SUFFIXES]
    print(f"[submission] {dst} | {len(names)} files | {size_mb:.1f} MB | roots {sorted(roots)}")
    problems = []
    if roots != {p}:
        problems.append("more than one root folder")
    if size_mb > LIMIT_MB:
        problems.append(f"zip is {size_mb:.1f} MB (guide recommends < {LIMIT_MB} MB)")
    if bad:
        problems.append(f"forbidden files: {bad[:5]}")
    if problems:
        sys.exit("[submission] check failed: " + "; ".join(problems))
    print("[submission] checks passed: name, single root, slides/code/report, size, no data/checkpoints/caches")


if __name__ == "__main__":
    main()
