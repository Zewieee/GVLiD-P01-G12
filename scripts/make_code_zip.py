"""Pack the code (no images, caches, runs or checkpoints) into dist/gvlid_code.zip for Colab.

    python scripts/make_code_zip.py

Upload the zip to Google Drive as MyDrive/gvlid/code.zip; the Colab notebook unpacks it when REPO_URL = "".
The zip contains a CODE_VERSION file (hash of the packed files), which every run records in env.json, so the
protocol check can tell whether all runs used the same code. Use this or GitHub, not a mix of both.
"""
from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "configs", "scripts", "splits", "data/audit", "notebooks", "docs", "results/final/ood_domains.md",
           "requirements.txt", "requirements-colab.txt", "README.md", ".gitignore"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pt", ".pyc", ".zip"}


def files_to_pack() -> list[Path]:
    out = []
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in sorted(p.rglob("*"))
                    if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix not in SKIP_SUFFIXES]
    return out


def main() -> None:
    files = files_to_pack()
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.relative_to(ROOT).as_posix().encode())
        digest.update(f.read_bytes())
    version = digest.hexdigest()[:10]
    out = ROOT / "dist" / "gvlid_code.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
        z.writestr("CODE_VERSION", f"{version} {datetime.now().isoformat(timespec='seconds')}\n")
    size_mb = out.stat().st_size / 2**20
    print(f"[zip] {len(files)} files, {size_mb:.1f} MB, CODE_VERSION {version} -> {out}")


if __name__ == "__main__":
    main()
