"""Imports OncoScope3D_GPU_Results.zip (produced by Step 20 of
notebooks/OncoScope3D_Final_GPU_Training.ipynb, downloaded from Google
Drive after a real Colab run) into the local backend, registering the
trained distillation student so improved/comparative inference modes
switch on automatically -- no other code change needed.

Usage:
    .venv\\Scripts\\python.exe scripts\\import_gpu_results.py path\\to\\OncoScope3D_GPU_Results.zip

Expects the zip to contain (as Step 20 of the notebook writes it):
    distilled_student_best.pt   -- state dict, strictly compatible with
                                    oncoscope.models.baseline.segresnet_reference
    control_student_best.pt     -- same, the non-distilled control arm
    provenance.json             -- training config/seed/split-hash, stored
                                    alongside the imported checkpoint
    gpu_results_per_patient.csv, gpu_results_summary.json  -- copied as-is
                                    into artifacts/m2c/ for the research
                                    endpoints to serve

Registers the DISTILLED student (Arm C) as the "improved" checkpoint,
since that is the scope-assigned contribution (missing-modality
robustness via feature distillation) -- the control student (Arm B) is
kept alongside for the backend/research layer to report the B-vs-C
ablation, not as the "improved" model itself.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(1)
    results_zip = Path(sys.argv[1])
    if not results_zip.exists():
        raise FileNotFoundError(results_zip)

    sys.path.insert(0, str(PROJECT_ROOT))
    from oncoscope.inference.model_registry import import_improved_checkpoint

    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(results_zip) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(f"{results_zip} failed its own integrity check")
            # Audit-correction (M2-C, confirmed finding #10): path-traversal guard before
            # extraction, matching the same check already in notebooks/OncoScope3D_Final_
            # GPU_Training.ipynb's Step 5 -- this script's input is normally a file the user
            # downloaded from their own Drive, but a malformed/hostile zip member path
            # (e.g. "../../../something") should still be refused, not silently extracted
            # outside tmp_path.
            for member in zf.namelist():
                target = (tmp_path / member).resolve()
                if not str(target).startswith(str(tmp_path.resolve())):
                    raise RuntimeError(f"refusing to extract unsafe path from {results_zip}: {member}")
            zf.extractall(tmp_path)

        distilled_path = tmp_path / "distilled_student_best.pt"
        if not distilled_path.exists():
            raise FileNotFoundError(f"distilled_student_best.pt not found inside {results_zip}")

        provenance_path = tmp_path / "provenance.json"
        provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}

        result = import_improved_checkpoint(distilled_path, metadata=provenance)
        print(f"Imported distilled student checkpoint -> {result.checkpoint_path}")
        print(f"Metadata written -> {result.metadata_path}")

        control_path = tmp_path / "control_student_best.pt"
        if control_path.exists():
            dest_dir = PROJECT_ROOT / "data" / "checkpoints" / "control_student"
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(control_path, dest_dir / "model.pt")
            print(f"Also copied the control (non-distilled) student -> {dest_dir / 'model.pt'} (for B-vs-C ablation reporting, not registered as 'improved')")

        results_dest = PROJECT_ROOT / "artifacts" / "m2c"
        results_dest.mkdir(parents=True, exist_ok=True)
        for name in ("gpu_results_per_patient.csv", "gpu_results_summary.json", "wt_dice_comparison.png"):
            src = tmp_path / name
            if src.exists():
                shutil.copy(src, results_dest / name)
                print(f"Copied {name} -> {results_dest / name}")

    print("\nDone. /api/v1/system/capabilities and /api/v1/system/model-registry will now report "
          "the improved checkpoint as available; submitting a job with mode='improved' or "
          "'comparative' will use it on the next backend request (no restart required -- the "
          "registry checks the filesystem, not an in-memory flag).")


if __name__ == "__main__":
    main()
