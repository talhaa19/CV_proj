"""HTTP check of the AdaMM workflow with and without T1Gd, and of the
refined variant.

    python scripts/verify_http_refinement.py --base-url http://127.0.0.1:8001 [--out result.json]

For each case it creates a study, uploads genuine validation-patient MRI,
runs real AdaMM inference through the API and checks:

- the AdaMM (variant "adamm") result: measurements, slices, meshes, exports;
- POST /jobs/{id}/refinement: provenance, and that the AdaMM mask file is
  byte-identical before and after;
- variant "refined": the NIfTI export matches the recorded SHA-256, is
  binary with mutually exclusive classes, and is a voxel subset of the
  AdaMM mask (nothing added or relabeled); measurements, JSON export,
  slices and meshes all describe that mask;
- the same refinement applied locally with the evaluation module
  (oncoscope.postprocessing.spatial_refinement, frozen configuration)
  gives a bit-identical mask, so the backend and the experiment run the
  same method;
- idempotency of a second POST.

Run it against a scratch backend: it writes studies and jobs into the
database of the backend it talks to. It sends X-API-Key from
ONCOSCOPE_API_KEY when that variable is set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.postprocessing.spatial_refinement import anatomical_foreground, load_selected_config, refine_segmentation  # noqa: E402
from oncoscope.preprocessing.adamm_transforms import patient_files  # noqa: E402

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
CACHE_DIR = ROOT / "data" / "processed" / "spatial_refinement_cache"
CASES = [
    ("complete", "BraTS-MET-00090-000", ["T1", "T1Gd", "T2", "FLAIR"]),
    ("missing_T1Gd", "BraTS-MET-00100-000", ["T1", "T2", "FLAIR"]),
]
CLASSES = ("NET", "ED", "ET")
ALL_MODALITIES = ("T1", "T1Gd", "T2", "FLAIR")


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.session = requests.Session()
        if os.environ.get("ONCOSCOPE_API_KEY"):
            self.session.headers["X-API-Key"] = os.environ["ONCOSCOPE_API_KEY"]

    def __call__(self, method: str, path: str, **kwargs) -> requests.Response:
        return self.session.request(method, f"{self.base}{path}", timeout=900, **kwargs)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _nifti_from_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mask.nii.gz"
        path.write_bytes(data)
        image = nib.load(str(path))
        return np.asarray(image.dataobj).copy(), image.affine.copy()


def _check(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def run_case(api: Client, label: str, pid: str, modalities: list[str]) -> dict:
    failures: list[str] = []
    files = patient_files(DATASET_ROOT / pid, pid)
    study_id = api("POST", "/api/v1/studies", json={"name": f"refinement-http-check-{label}-{pid}", "pipeline": "adamm"}).json()["id"]
    for modality in modalities:
        with open(files[modality], "rb") as f:
            r = api("POST", f"/api/v1/studies/{study_id}/upload", params={"modality": modality}, files={"file": (Path(files[modality]).name, f, "application/gzip")})
        _check(r.status_code == 200, f"upload {modality}: {r.status_code} {r.text[:200]}", failures)
    validation = api("POST", f"/api/v1/studies/{study_id}/validate").json()
    _check(validation.get("status") == "validated", f"validate: {validation}", failures)

    job_id = api("POST", f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
    started = time.time()
    while True:
        status = api("GET", f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed") or time.time() - started > 900:
            break
        time.sleep(2)
    if status["status"] != "completed":
        return {"label": label, "patient": pid, "modalities": modalities, "job_status": status, "failures": [f"job did not complete: {status}"]}
    inference_seconds = time.time() - started

    result = api("GET", f"/api/v1/jobs/{job_id}/result").json()
    expected_missing = sorted(set(ALL_MODALITIES) - set(modalities))
    _check(sorted(result["missing_modalities"]) == expected_missing, f"missing_modalities {result['missing_modalities']} != {expected_missing}", failures)
    _check(result["available_variants"] == ["adamm"] and result["refinement"] is None, f"before refinement: {result['available_variants']}, {result['refinement']}", failures)
    adamm_measurements = api("GET", f"/api/v1/jobs/{job_id}/measurements", params={"variant": "adamm"}).json()
    adamm_nifti = api("GET", f"/api/v1/jobs/{job_id}/export/nifti").content
    adamm_sha = _sha256(adamm_nifti)
    adamm_mask, affine = _nifti_from_bytes(adamm_nifti)
    _check(api("GET", f"/api/v1/jobs/{job_id}/export/json").json()["variant"] == "adamm", "default JSON export is not variant adamm", failures)
    _check(api("GET", f"/api/v1/jobs/{job_id}/measurements", params={"variant": "refined"}).status_code == 404, "refined measurements before POST did not 404", failures)

    post = api("POST", f"/api/v1/jobs/{job_id}/refinement")
    _check(post.status_code == 200, f"POST refinement: {post.status_code} {post.text[:300]}", failures)
    provenance = post.json() if post.status_code == 200 else {}
    if post.status_code != 200:
        return {"label": label, "patient": pid, "failures": failures}
    _check(provenance["source_mask_sha256"] == adamm_sha, "source_mask_sha256 differs from the AdaMM export", failures)
    _check(_sha256(api("GET", f"/api/v1/jobs/{job_id}/export/nifti").content) == adamm_sha, "AdaMM export changed after refinement", failures)
    _check(api("GET", f"/api/v1/jobs/{job_id}/measurements", params={"variant": "adamm"}).json() == adamm_measurements, "AdaMM measurements changed after refinement", failures)
    _check(provenance["foreground_modalities"] == sorted(modalities), f"foreground_modalities {provenance['foreground_modalities']}", failures)

    refined_nifti = api("GET", f"/api/v1/jobs/{job_id}/export/nifti", params={"variant": "refined"}).content
    _check(_sha256(refined_nifti) == provenance["refined_mask_sha256"], "refined export SHA-256 differs from provenance", failures)
    refined_mask, refined_affine = _nifti_from_bytes(refined_nifti)
    _check(refined_mask.shape == adamm_mask.shape and np.allclose(refined_affine, affine), "refined geometry differs", failures)
    _check(set(np.unique(refined_mask)) <= {0, 1}, "refined mask is not binary", failures)
    _check(int(refined_mask.sum(axis=-1).max()) <= 1, "refined classes overlap", failures)
    _check(not np.any(refined_mask.astype(bool) & ~adamm_mask.astype(bool)), "refined mask has voxels or labels the AdaMM mask does not", failures)
    voxels_after = {c: int(refined_mask[..., i].sum()) for i, c in enumerate(CLASSES)}
    _check(voxels_after == provenance["voxels_after"], f"voxels_after {provenance['voxels_after']} != export {voxels_after}", failures)

    # The evaluation module, with the frozen configuration, on the same AdaMM mask and inputs.
    config, _ = load_selected_config()
    images = [np.asarray(nib.load(files[m]).dataobj) for m in modalities]
    local, _ = refine_segmentation(adamm_mask.transpose(3, 0, 1, 2).astype(np.uint8), anatomical_foreground(images), float(abs(np.linalg.det(affine[:3, :3]))), config)
    _check(np.array_equal(local.transpose(1, 2, 3, 0), refined_mask.astype(np.uint8)), "backend refinement differs from the evaluation module", failures)

    voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))
    refined_measurements = api("GET", f"/api/v1/jobs/{job_id}/measurements", params={"variant": "refined"}).json()
    for c in CLASSES:
        _check(abs(refined_measurements[c]["total_volume_mm3"] - voxels_after[c] * voxel_volume) < 1e-6, f"{c} refined volume mismatch", failures)
    refined_json = api("GET", f"/api/v1/jobs/{job_id}/export/json", params={"variant": "refined"}).json()
    _check(refined_json["variant"] == "refined" and refined_json["measurements"] == refined_measurements, "refined JSON export does not match refined measurements", failures)
    _check(refined_json["job"]["available_variants"] == ["adamm", "refined"], "available_variants after refinement", failures)

    axial = int(np.argmax(refined_mask.any(axis=-1).sum(axis=(0, 1)))) if refined_mask.any() else refined_mask.shape[2] // 2
    sliced = api("GET", f"/api/v1/jobs/{job_id}/slices/axial/{axial}", params={"region": "ED", "variant": "refined"})
    _check(sliced.status_code == 200 and sliced.json().get("variant") == "refined", f"refined slice: {sliced.status_code}", failures)
    meshes = {}
    for c in CLASSES:
        r = api("GET", f"/api/v1/jobs/{job_id}/mesh/{c}", params={"variant": "refined", "format": "glb"})
        meshes[c] = r.status_code
        expected = 200 if voxels_after[c] else 404
        _check(r.status_code == expected and (expected != 200 or r.content[:4] == b"glTF"), f"refined {c} mesh: {r.status_code}, expected {expected}", failures)

    again = api("POST", f"/api/v1/jobs/{job_id}/refinement").json()
    _check(again.get("created") is False and again.get("refined_mask_sha256") == provenance["refined_mask_sha256"], "second POST was not idempotent", failures)

    cache_agreement = None
    cache_path = CACHE_DIR / f"{pid}__{label}.nii.gz"
    if cache_path.exists():
        cached = np.asarray(nib.load(str(cache_path)).dataobj)
        api_labels = np.zeros(adamm_mask.shape[:3], dtype=np.uint8)
        for i in range(3):
            api_labels[adamm_mask[..., i] > 0] = i + 1
        cache_agreement = {"identical": bool(np.array_equal(api_labels, cached)), "differing_voxels": int((api_labels != cached).sum())}

    return {
        "label": label, "patient": pid, "modalities": modalities,
        "job_seconds_wall": round(inference_seconds, 1),
        "adamm_voxels": {c: int(adamm_mask[..., i].sum()) for i, c in enumerate(CLASSES)},
        "refinement": {k: provenance[k] for k in ("config", "test_verdict", "voxels_before", "voxels_after", "removed_outside_foreground_voxels", "components_considered", "components_removed", "removed_component_volume_mm3", "latency_seconds", "foreground_modalities")},
        "refined_mesh_status": meshes,
        "api_mask_vs_evaluation_cache": cache_agreement,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="the backend to exercise; use a scratch instance")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    args = parser.parse_args()
    api = Client(args.base_url)
    capabilities = api("GET", "/api/v1/system/capabilities").json()
    results = {"base_url": args.base_url, "spatial_refinement_capability": capabilities.get("spatial_refinement"), "cases": []}
    for label, pid, modalities in CASES:
        print(f"{label}: {pid} {modalities}", flush=True)
        case = run_case(api, label, pid, modalities)
        results["cases"].append(case)
        print(json.dumps(case, indent=2), flush=True)
    results["all_passed"] = all(not c["failures"] for c in results["cases"])
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    print("ALL CHECKS PASSED" if results["all_passed"] else "FAILURES: " + "; ".join(f for c in results["cases"] for f in c["failures"]))
    sys.exit(0 if results["all_passed"] else 1)


if __name__ == "__main__":
    main()
