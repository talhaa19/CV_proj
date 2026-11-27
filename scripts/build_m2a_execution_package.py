"""Builds the Gate 7 execution-ready package: a lightweight ZIP of repository
code, configs, frozen manifests, dependency specs, the Colab notebook, and
execution instructions -- explicitly excluding raw datasets, local venvs,
large caches, credentials, and downloaded archives.
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = PROJECT_ROOT / "artifacts" / "m2a" / "oncoscope3d_m2a_execution_package.zip"

INCLUDE_DIRS = ["oncoscope", "tests", "docs", "scripts", "configs", "notebooks", "data/manifests", "artifacts/m1"]
INCLUDE_FILES = [".gitignore", "CLAUDE.md", "README.md", "requirements.txt"]

EXCLUDE_SUFFIXES = {".pyc", ".pt", ".pth", ".ckpt", ".tar", ".nii", ".nii.gz", ".dcm", ".zip"}
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", "raw", "processed", "checkpoints", "m2a"}
EXCLUDE_NAME_PATTERNS = {".env", "credentials.json"}


def should_exclude(path: Path) -> bool:
    if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
        return True
    if path.name in EXCLUDE_NAME_PATTERNS or path.name.startswith(".env"):
        return True
    if any(path.name.endswith(suffix) for suffix in EXCLUDE_SUFFIXES):
        return True
    return False


def iter_included_files():
    for rel_dir in INCLUDE_DIRS:
        base = PROJECT_ROOT / rel_dir
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and not should_exclude(path):
                yield path
    for rel_file in INCLUDE_FILES:
        path = PROJECT_ROOT / rel_file
        if path.exists():
            yield path


def main() -> None:
    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(set(iter_included_files()))

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            arcname = Path("oncoscope3d") / path.relative_to(PROJECT_ROOT)
            zf.write(path, arcname)

    size_bytes = OUTPUT_ZIP.stat().st_size
    sha256 = hashlib.sha256(OUTPUT_ZIP.read_bytes()).hexdigest()

    print(f"files packaged: {len(files)}")
    print(f"zip path: {OUTPUT_ZIP}")
    print(f"zip size: {size_bytes:,} bytes ({size_bytes / 1e6:.2f} MB)")
    print(f"zip sha256: {sha256}")

    # a few spot-checks that exclusions actually worked, not just assumed
    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        names = zf.namelist()
        assert not any("/.venv" in n for n in names), "a venv leaked into the package"
        assert not any(n.endswith((".tar", ".nii.gz", ".pt")) for n in names), "a large/raw artifact leaked into the package"
        assert any("oncoscope3d/oncoscope/" in n for n in names), "package looks empty of actual code"
        assert any("M2A_Baseline_GPU_Pilot.ipynb" in n for n in names), "the Colab notebook is missing from the package"
    print("exclusion spot-checks passed")


if __name__ == "__main__":
    main()
