"""M2-C audit-correction item #13: a small, versioned, CODE-ONLY zip that
patches an already-extracted copy of the original (v1) data-inclusive GPU
package in place -- oncoscope/ source, scripts/, the notebook, docs, and
data/manifests/ (all tiny JSON, including the new package_version.json
marker Step 7 now checks), but NOT the multi-GB dataset and NOT the
checkpoint (unchanged by any of these corrections, no need to re-upload it).

Usage:
    .venv\\Scripts\\python.exe scripts\\build_correction_patch_zip.py [output_dir]

In Colab: upload this zip to the same Drive location as the original
package, extract it on top of the already-extracted v1 package's
PROJECT_ROOT (overwriting just the patched files), then continue -- Step 7
verifies the result is version v2 before proceeding.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "artifacts" / "m2c"
OUTPUT_ZIP = OUTPUT_DIR / "OncoScope3D_Correction_Patch_v2.zip"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_final_gpu_package import EXCLUDE_DIR_NAMES, STORE_SUFFIXES  # noqa: E402

CODE_INCLUDE_DIRS = ["oncoscope", "configs", "docs", "scripts", "data/manifests"]
CODE_INCLUDE_FILES = [".gitignore", "CLAUDE.md", "README.md", "requirements.txt"]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "OncoScope3D_Final_GPU_Training.ipynb"
VERSION_PATH = PROJECT_ROOT / "data" / "manifests" / "package_version.json"


def iter_patch_files():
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
    if NOTEBOOK_PATH.exists():
        yield NOTEBOOK_PATH, NOTEBOOK_PATH.relative_to(PROJECT_ROOT)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not VERSION_PATH.exists():
        raise RuntimeError(f"{VERSION_PATH} missing -- create it before building the correction patch")
    version = json.loads(VERSION_PATH.read_text())["version"]

    files = list(iter_patch_files())
    print(f"patch files: {len(files)} (version {version})")

    with zipfile.ZipFile(OUTPUT_ZIP, "w", allowZip64=True) as zf:
        for path, arcname in files:
            compress = zipfile.ZIP_STORED if path.suffix in STORE_SUFFIXES else zipfile.ZIP_DEFLATED
            zf.write(path, Path("oncoscope3d") / arcname, compress_type=compress)

    size_bytes = OUTPUT_ZIP.stat().st_size
    sha256 = hashlib.sha256()
    with open(OUTPUT_ZIP, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)

    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        assert zf.testzip() is None, "correction patch zip failed its own integrity check"
        names = zf.namelist()
        assert any(n.endswith("package_version.json") for n in names), "version marker missing from correction patch"
        assert not any(".nii" in n for n in names), "a dataset file leaked into the code-only correction patch"
        assert not any(n.endswith("model.pt") for n in names), "the checkpoint leaked into the code-only correction patch"

    print(f"zip path: {OUTPUT_ZIP}")
    print(f"zip size: {size_bytes:,} bytes ({size_bytes / 1e6:.2f} MB)")
    print(f"zip sha256: {sha256.hexdigest()}")
    print(json.dumps({"version": version, "sha256": sha256.hexdigest(), "size_bytes": size_bytes}))


if __name__ == "__main__":
    main()
