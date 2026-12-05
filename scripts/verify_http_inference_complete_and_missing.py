"""One-off verification (2026-12-05, CSV integrity recovery, item 16):
real end-to-end HTTP inference against the real, persistent port-8000
backend (not a throwaway demo instance), for BOTH a complete-modality
study and a missing-modality study, confirming genuine AdaMM inference,
source retrieval, overlays, measurements, GLB export, and JSON/NIfTI
export all work over HTTP on real data -- not just unit-tested in
isolation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.preprocessing.adamm_transforms import patient_files

BASE = "http://127.0.0.1:8000"
DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"


def run_case(label: str, patient_id: str, modalities: list[str]) -> dict:
    print(f"\n=== {label}: patient={patient_id}, modalities={modalities} ===")
    files = patient_files(DATASET_ROOT / patient_id, patient_id)

    study = requests.post(f"{BASE}/api/v1/studies", json={"name": f"recovery-verify-{label}-{patient_id}", "pipeline": "adamm"}).json()
    study_id = study["id"]
    for modality in modalities:
        with open(files[modality], "rb") as f:
            r = requests.post(f"{BASE}/api/v1/studies/{study_id}/upload", params={"modality": modality},
                               files={"file": (Path(files[modality]).name, f, "application/gzip")})
            assert r.status_code == 200, f"upload {modality} failed: {r.status_code} {r.text}"

    validate = requests.post(f"{BASE}/api/v1/studies/{study_id}/validate").json()
    print(f"  validate: {validate.get('status')}")
    assert validate["status"] == "validated", validate

    study_detail = requests.get(f"{BASE}/api/v1/studies/{study_id}").json()
    for sf in study_detail.get("files", []):
        src = requests.get(f"{BASE}/api/v1/studies/{study_id}/files/{sf['id']}/source")
        assert src.status_code == 200, f"source retrieval for file {sf['id']} failed: {src.status_code}"
    print(f"  source retrieval verified for {len(study_detail.get('files', []))} uploaded files")

    job = requests.post(f"{BASE}/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()
    job_id = job["job_id"]
    deadline = time.time() + 300
    status = None
    while time.time() < deadline:
        status = requests.get(f"{BASE}/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(2)
    print(f"  job status: {status['status']}")
    assert status["status"] == "completed", status

    result = requests.get(f"{BASE}/api/v1/jobs/{job_id}/result").json()
    voxel_counts = result.get("voxel_counts", {})
    print(f"  model_variant: {result.get('model_variant')}, voxel_counts: {voxel_counts}")
    assert result.get("model_variant") == "adamm", result

    slice_resp = requests.get(f"{BASE}/api/v1/jobs/{job_id}/slices/axial/48", params={"region": "NET", "variant": "adamm"})
    measurements = requests.get(f"{BASE}/api/v1/jobs/{job_id}/measurements", params={"variant": "adamm"}).json()
    nifti_resp = requests.get(f"{BASE}/api/v1/jobs/{job_id}/export/nifti")
    json_export = requests.get(f"{BASE}/api/v1/jobs/{job_id}/export/json")

    for name, resp in [("slice", slice_resp), ("nifti export", nifti_resp), ("json export", json_export)]:
        print(f"  {name}: HTTP {resp.status_code} ({len(resp.content)} bytes)")
        assert resp.status_code == 200, f"{name} failed: {resp.status_code} {resp.text[:300]}"

    # Mesh generation for a region with zero segmented voxels honestly 404s ("nothing to mesh")
    # rather than returning an empty/fake mesh -- this model's known-poor Dice on several regions
    # (see evaluation_summary.json) means that is a real, expected outcome for some (region,
    # patient) combinations, not a bug. Try every region and accept either a real GLB or that
    # honest 404; only a genuinely unexpected status is a failure.
    mesh_ok = False
    for region in ("ED", "ET", "NET"):
        mesh_resp = requests.get(f"{BASE}/api/v1/jobs/{job_id}/mesh/{region}", params={"variant": "adamm", "format": "glb"})
        if mesh_resp.status_code == 200:
            print(f"  mesh ({region}): HTTP 200 ({len(mesh_resp.content)} bytes)")
            mesh_ok = True
            break
        assert mesh_resp.status_code == 404 and "nothing to mesh" in mesh_resp.text, f"mesh ({region}) failed unexpectedly: {mesh_resp.status_code} {mesh_resp.text[:300]}"
        print(f"  mesh ({region}): HTTP 404 (no segmented voxels for this region -- real model output, not an error)")
    assert mesh_ok, f"no region had any segmented voxels to mesh for job {job_id} -- cannot verify real GLB export on this case"

    print(f"  measurements keys: {list(measurements.keys())[:8]}")
    return {"study_id": study_id, "job_id": job_id, "model_variant": result.get("model_variant"),
            "net_voxels": result.get("net_voxels"), "ed_voxels": result.get("ed_voxels"), "et_voxels": result.get("et_voxels")}


def main() -> None:
    split = json.loads(SPLIT_PATH.read_text())["split"]
    val_ids = split["val"]
    complete_patient = val_ids[0]
    missing_patient = val_ids[1]

    results = {}
    results["complete"] = run_case("complete-modality", complete_patient, ["T1", "T1Gd", "T2", "FLAIR"])
    results["missing_T1Gd"] = run_case("missing-T1Gd", missing_patient, ["T1", "T2", "FLAIR"])

    out_path = ROOT / "artifacts" / "adamm_cpu" / "http_inference_verification_result.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nAll HTTP verification cases passed. Written to {out_path}")


if __name__ == "__main__":
    main()
