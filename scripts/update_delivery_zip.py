"""Adds the spatial-refinement contribution to the final delivery ZIP.

    python scripts/update_delivery_zip.py

Copies every entry of OncoScope3D_AdaMM_Final_Delivery.zip unchanged, adds
the refinement evidence under spatial_refinement/ plus the current
README.md, and writes spatial_refinement/provenance.json with the SHA-256 of
each added file. The new archive is written to a temporary file, checked
(CRC of every entry, every original entry present) and only then moved over
the old one. The ZIP stays outside git (see .gitignore).
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "OncoScope3D_AdaMM_Final_Delivery.zip"
REFINEMENT_DIR = ROOT / "artifacts" / "spatial_refinement"
ADDED = {
    "README.md": ROOT / "README.md",
    "spatial_refinement/CONTRIBUTION.md": ROOT / "docs" / "research" / "spatial_refinement_contribution.md",
    "spatial_refinement/CODEX_SPATIAL_REFINEMENT_API.md": ROOT / "docs" / "handoff" / "CODEX_SPATIAL_REFINEMENT_API.md",
    "spatial_refinement/RESULTS.md": REFINEMENT_DIR / "RESULTS.md",
    "spatial_refinement/experiment_artifact.json": REFINEMENT_DIR / "experiment_artifact.json",
    "spatial_refinement/validation_per_case.csv": REFINEMENT_DIR / "validation_per_case.csv",
    "spatial_refinement/test_per_case.csv": REFINEMENT_DIR / "test_per_case.csv",
    "spatial_refinement/validation_summary.json": REFINEMENT_DIR / "validation_summary.json",
    "spatial_refinement/test_summary.json": REFINEMENT_DIR / "test_summary.json",
    "spatial_refinement/lost_lesions.json": REFINEMENT_DIR / "lost_lesions.json",
    "spatial_refinement/figures/index.json": REFINEMENT_DIR / "figures" / "index.json",
    "spatial_refinement/spatial_refinement_protocol.json": ROOT / "configs" / "spatial_refinement_protocol.json",
    "spatial_refinement/spatial_refinement_selected.json": ROOT / "configs" / "spatial_refinement_selected.json",
    "spatial_refinement/code/spatial_refinement.py": ROOT / "oncoscope" / "postprocessing" / "spatial_refinement.py",
    "spatial_refinement/code/run_spatial_refinement_evaluation.py": ROOT / "scripts" / "run_spatial_refinement_evaluation.py",
    "spatial_refinement/code/verify_http_refinement.py": ROOT / "scripts" / "verify_http_refinement.py",
    "spatial_refinement/spatial_refinement_protocol_v2.json": ROOT / "configs" / "spatial_refinement_protocol_v2.json",
    "spatial_refinement/confirmatory_v2/RESULTS.md": REFINEMENT_DIR / "confirmatory_v2" / "RESULTS.md",
    "spatial_refinement/confirmatory_v2/summary.json": REFINEMENT_DIR / "confirmatory_v2" / "summary.json",
    "spatial_refinement/confirmatory_v2/per_case.csv": REFINEMENT_DIR / "confirmatory_v2" / "per_case.csv",
    "spatial_refinement/confirmatory_v2/experiment_artifact.json": REFINEMENT_DIR / "confirmatory_v2" / "experiment_artifact.json",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    added = dict(ADDED)
    for figure in sorted((REFINEMENT_DIR / "figures").glob("*.png")):
        added[f"spatial_refinement/figures/{figure.name}"] = figure
    for figure in sorted((REFINEMENT_DIR / "confirmatory_v2" / "figures").glob("*.png")):
        added[f"spatial_refinement/confirmatory_v2/figures/{figure.name}"] = figure
    missing = [name for name, path in added.items() if not path.exists()]
    if missing:
        raise SystemExit(f"refusing to build an incomplete delivery, missing: {missing}")

    tmp_path = ZIP_PATH.with_name(f".{ZIP_PATH.name}.tmp")
    with zipfile.ZipFile(ZIP_PATH) as source, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as target:
        original = [info for info in source.infolist() if info.filename not in added and info.filename != "spatial_refinement/provenance.json"]
        for info in original:
            target.writestr(info, source.read(info.filename))
        for name, path in added.items():
            target.write(path, arcname=name)
        target.writestr("spatial_refinement/provenance.json", json.dumps({
            "built_at": datetime.now(timezone.utc).isoformat(),
            "sha256": {name: _sha256(path) for name, path in added.items()},
        }, indent=2))

    with zipfile.ZipFile(tmp_path) as check:
        bad = check.testzip()
        names = set(check.namelist())
    if bad is not None or not all(info.filename in names for info in original):
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(f"verification failed (bad entry: {bad}); the original ZIP was left untouched")
    os.replace(tmp_path, ZIP_PATH)
    print(f"{ZIP_PATH.name}: {len(original)} original entries kept, {len(added) + 1} added, {ZIP_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
