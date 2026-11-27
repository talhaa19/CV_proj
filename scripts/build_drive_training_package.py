"""Builds the Google-Drive-based training package: code + frozen manifests +
configs + the complete validated 484-patient LABELED dataset (imagesTr,
labelsTr, dataset.json). Excludes the 266 unlabeled imagesTs challenge
images, the redundant 7.6GB source .tar (already extracted), and macOS
AppleDouble junk files ("._*") found alongside the real NIfTI files.

Unlike artifacts/m2a's package (code only, no data, meant to accompany a
git clone), this package is meant to be uploaded to Google Drive ONCE and
self-contained from there -- no GitHub dependency, no repeated dataset
download.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "artifacts"
OUTPUT_ZIP = OUTPUT_DIR / "oncoscope3d_drive_training_package.zip"

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour"

CODE_INCLUDE_DIRS = ["oncoscope", "data/manifests", "configs", "docs"]
CODE_INCLUDE_FILES = [".gitignore", "CLAUDE.md", "README.md", "requirements.txt"]

# Already-compressed NIfTI data: store, don't waste time re-deflating it.
STORE_SUFFIXES = {".gz", ".nii"}
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", "checkpoints", "m2a"}


def is_real_nifti(path: Path) -> bool:
    """Excludes macOS AppleDouble junk files (._BRATS_xxx.nii.gz) that sit
    alongside the real files on this filesystem -- confirmed present (39
    files, 39KB total) via a direct `find` before writing this script."""
    return path.name.startswith("BRATS_") and not path.name.startswith("._")


def iter_dataset_files():
    for sub in ["imagesTr", "labelsTr"]:
        base = DATASET_DIR / sub
        for path in sorted(base.glob("*.nii.gz")):
            if is_real_nifti(path):
                yield path, Path("data/raw/msd_task01/Task01_BrainTumour") / sub / path.name
    dataset_json = DATASET_DIR / "dataset.json"
    yield dataset_json, Path("data/raw/msd_task01/Task01_BrainTumour/dataset.json")


def iter_code_files():
    for rel_dir in CODE_INCLUDE_DIRS:
        base = PROJECT_ROOT / rel_dir
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                continue
            yield path, path.relative_to(PROJECT_ROOT)
    for rel_file in CODE_INCLUDE_FILES:
        path = PROJECT_ROOT / rel_file
        if path.exists():
            yield path, Path(rel_file)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_files = list(iter_dataset_files())
    code_files = list(iter_code_files())
    n_images = sum(1 for p, arc in dataset_files if "imagesTr" in arc.parts)
    n_labels = sum(1 for p, arc in dataset_files if "labelsTr" in arc.parts)
    print(f"dataset: {n_images} imagesTr + {n_labels} labelsTr + dataset.json")
    print(f"code/config/manifest files: {len(code_files)}")

    with zipfile.ZipFile(OUTPUT_ZIP, "w") as zf:
        for path, arcname in code_files:
            zf.write(path, Path("oncoscope3d") / arcname, compress_type=zipfile.ZIP_DEFLATED)
        for path, arcname in dataset_files:
            compress = zipfile.ZIP_STORED if path.suffix in STORE_SUFFIXES else zipfile.ZIP_DEFLATED
            zf.write(path, Path("oncoscope3d") / arcname, compress_type=compress)

    size_bytes = OUTPUT_ZIP.stat().st_size
    print("computing sha256 (this reads the whole zip once)...")
    sha256 = hashlib.sha256()
    with open(OUTPUT_ZIP, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)

    print(f"zip path: {OUTPUT_ZIP}")
    print(f"zip size: {size_bytes:,} bytes ({size_bytes / 1e9:.2f} GB)")
    print(f"zip sha256: {sha256.hexdigest()}")

    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        names = zf.namelist()
        assert not any("imagesTs" in n for n in names), "unlabeled challenge images leaked into the package"
        assert not any(n.endswith(".tar") for n in names), "the redundant source archive leaked into the package"
        assert not any("._BRATS" in n for n in names), "macOS junk files leaked into the package"
        assert sum(1 for n in names if "/imagesTr/" in n) == 484, "imagesTr count is not 484"
        assert sum(1 for n in names if "/labelsTr/" in n) == 484, "labelsTr count is not 484"
        assert any(n.endswith("dataset.json") for n in names)
    print("exclusion and count spot-checks passed: 484 imagesTr, 484 labelsTr, no imagesTs/tar/junk")


if __name__ == "__main__":
    main()
