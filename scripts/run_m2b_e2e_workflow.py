"""M2-B Task 8: real end-to-end HTTP workflow against a LIVE uvicorn server
(not FastAPI TestClient -- an actual running process, actual HTTP, actual
sockets). Exercises: create study -> upload 4 real modality files -> validate
-> submit baseline job -> poll -> result -> slice -> measurements -> mesh ->
export. Uses one val-split patient's real MSD data. Counts toward the
session's 60-minute inference-compute budget (one more real inference).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"
PATIENT = "BRATS_006"  # val-split, distinct from the e2e-irrelevant Task 3 subset overlap is fine (same patient reused is OK -- different purpose)
IMAGE_PATH = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr" / f"{PATIENT}.nii.gz"


def main():
    client = httpx.Client(timeout=180.0)
    results = {}

    r = client.get(f"{BASE_URL}/api/v1/system/ready")
    print("ready:", r.status_code, r.json())
    assert r.status_code == 200

    r = client.post(f"{BASE_URL}/api/v1/studies", json={"name": f"e2e-{PATIENT}"})
    assert r.status_code == 200, r.text
    study_id = r.json()["id"]
    print("created study", study_id)

    img = nib.load(str(IMAGE_PATH))
    data = np.asarray(img.dataobj, dtype=np.float32)
    modality_order = ["FLAIR", "T1w", "T1gd", "T2w"]
    for i, name in enumerate(modality_order):
        buf_path = ROOT / "artifacts" / "m2b" / f"_e2e_{name}.nii.gz"
        nib.save(nib.Nifti1Image(data[..., i], img.affine), str(buf_path))
        with open(buf_path, "rb") as f:
            r = client.post(
                f"{BASE_URL}/api/v1/studies/{study_id}/upload",
                params={"modality": name},
                files={"file": (f"{name}.nii.gz", f, "application/gzip")},
            )
        assert r.status_code == 200, r.text
        print("uploaded", name, r.json()["sha256"][:12])

    r = client.post(f"{BASE_URL}/api/v1/studies/{study_id}/validate")
    assert r.status_code == 200, r.text
    print("validate:", r.json())
    assert r.json()["missing_modalities"] == []

    r = client.post(f"{BASE_URL}/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    print("submitted job", job_id)

    t0 = time.perf_counter()
    while True:
        r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}")
        status = r.json()
        print("poll:", status)
        if status["status"] in ("completed", "failed"):
            break
        if time.perf_counter() - t0 > 170:
            print("TIMEOUT waiting for job")
            sys.exit(1)
        time.sleep(3)

    assert status["status"] == "completed", status
    results["job_wall_clock_from_submit"] = time.perf_counter() - t0

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/result")
    assert r.status_code == 200, r.text
    print("result:", r.json())
    results["result"] = r.json()

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/slices/axial/80", params={"region": "WT"})
    assert r.status_code == 200, r.text
    print("slice axial/80 WT: shape", r.json()["shape"], "png bytes b64 len", len(r.json()["png_base64"]))

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/measurements")
    assert r.status_code == 200, r.text
    meas = r.json()
    print("measurements WT:", {k: meas["WT"][k] for k in ("total_volume_mm3", "lesion_count")})
    results["measurements"] = {k: meas[k] for k in ("TC", "WT", "ET")}

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/mesh/WT")
    print("mesh WT:", r.status_code, "bytes:", len(r.content) if r.status_code == 200 else r.text)
    assert r.status_code in (200, 404)  # 404 is a valid real outcome if WT has no voxels, which it won't here
    results["mesh_status"] = r.status_code
    results["mesh_bytes"] = len(r.content) if r.status_code == 200 else 0

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/export/nifti")
    assert r.status_code == 200
    export_path = ROOT / "artifacts" / "m2b" / "e2e_export_mask.nii.gz"
    export_path.write_bytes(r.content)
    print("exported nifti to", export_path, len(r.content), "bytes")

    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/export/json")
    assert r.status_code == 200
    (ROOT / "artifacts" / "m2b" / "e2e_export_result.json").write_text(r.text)

    r = client.get(f"{BASE_URL}/api/v1/dashboard")
    print("dashboard:", r.json())

    # negative paths against the LIVE server
    r = client.get(f"{BASE_URL}/api/v1/studies/does-not-exist")
    assert r.status_code == 404
    r = client.get(f"{BASE_URL}/api/v1/jobs/{job_id}/slices/axial/999999", params={"region": "WT"})
    assert r.status_code == 400
    r = client.post(f"{BASE_URL}/api/v1/whole-body/jobs")
    assert r.status_code == 503

    import json
    (ROOT / "artifacts" / "m2b" / "e2e_workflow_results.json").write_text(json.dumps(results, indent=2, default=str))
    print("\nE2E WORKFLOW PASSED. study_id=", study_id, "job_id=", job_id)


if __name__ == "__main__":
    main()
