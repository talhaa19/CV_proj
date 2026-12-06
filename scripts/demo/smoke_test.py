"""End-to-end check of a running demo backend with the bundled MRI samples:
genuine AdaMM inference with all four modalities, and without T1Gd.

    python scripts/demo/smoke_test.py [--base-url http://127.0.0.1:8765] [--save-masks DIR] [--keep] [--out result.json]

For each case it creates a study, uploads the sample files, validates, runs
an AdaMM job and waits for it, then reads the result, measurements, a
slice, a mesh, both exports and the refined variant, and checks that they
agree with each other. The studies it creates are deleted at the end unless
--keep is given. Standard library plus the bundle's numpy and nibabel only,
so it runs in the demo's own environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "demo_samples"
SUFFIX = {"T1": "t1n", "T1Gd": "t1c", "T2": "t2w", "FLAIR": "t2f"}
CASES = [
    ("complete", "BraTS-MET-00090-000", ["T1", "T1Gd", "T2", "FLAIR"]),
    ("missing_T1Gd", "BraTS-MET-00100-000", ["T1", "T2", "FLAIR"]),
]
CLASSES = ("NET", "ED", "ET")


class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
             upload: tuple[str, bytes] | None = None, timeout: float = 120) -> tuple[int, bytes, dict]:
        url = f"{self.base}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        headers, data = {}, None
        if body is not None:
            headers["Content-Type"], data = "application/json", json.dumps(body).encode()
        if upload is not None:
            boundary = uuid.uuid4().hex
            name, content = upload
            data = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                    f"Content-Type: application/gzip\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        # Header names in lower case: dict() of the response headers keeps the
        # server's spelling, and uvicorn sends them in lower case.
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read(), {k.lower(): v for k, v in response.headers.items()}
        except urllib.error.HTTPError as e:
            return e.code, e.read(), {k.lower(): v for k, v in e.headers.items()}

    def json(self, method: str, path: str, **kwargs) -> tuple[int, dict]:
        status, content, _ = self.call(method, path, **kwargs)
        try:
            return status, json.loads(content)
        except ValueError:
            return status, {"raw": content[:300].decode("latin-1")}


def _mask(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mask.nii.gz"
        path.write_bytes(content)
        image = nib.load(str(path))
        return np.asarray(image.dataobj).copy(), image.affine.copy()


def run_case(api: Api, label: str, pid: str, modalities: list[str], save_dir: Path | None) -> dict:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    status, study = api.json("POST", "/api/v1/studies", body={"name": f"demo smoke test {label} {pid}", "pipeline": "adamm"})
    if status != 200:
        return {"label": label, "failures": [f"create study: {status} {study}"]}
    study_id = study["id"]
    for modality in modalities:
        path = SAMPLES / pid / f"{pid}-{SUFFIX[modality]}.nii.gz"
        status, uploaded = api.json("POST", f"/api/v1/studies/{study_id}/upload", params={"modality": modality}, upload=(path.name, path.read_bytes()))
        check(status == 200 and uploaded.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest(), f"upload {modality}: {status} {uploaded}")
    status, validation = api.json("POST", f"/api/v1/studies/{study_id}/validate")
    check(validation.get("status") == "validated", f"validate: {status} {validation}")

    status, job = api.json("POST", f"/api/v1/studies/{study_id}/jobs", body={"mode": "adamm"})
    if status != 200:
        return {"label": label, "study_id": study_id, "failures": failures + [f"submit job: {status} {job}"]}
    job_id, started = job["job_id"], time.monotonic()
    while True:
        _, state = api.json("GET", f"/api/v1/jobs/{job_id}")
        if state.get("status") in ("completed", "failed", "cancelled") or time.monotonic() - started > 1200:
            break
        time.sleep(2)
    seconds = round(time.monotonic() - started, 1)
    if state.get("status") != "completed":
        return {"label": label, "study_id": study_id, "failures": failures + [f"job did not complete: {state}"]}

    _, result = api.json("GET", f"/api/v1/jobs/{job_id}/result")
    expected_missing = sorted(set(SUFFIX) - set(modalities))
    check(sorted(result.get("missing_modalities", [])) == expected_missing, f"missing_modalities {result.get('missing_modalities')} != {expected_missing}")
    check(result.get("model_variant") == "adamm", f"model_variant {result.get('model_variant')}")

    status, nifti, _ = api.call("GET", f"/api/v1/jobs/{job_id}/export/nifti")
    check(status == 200, f"NIfTI export: {status}")
    mask, affine = _mask(nifti)
    reference = nib.load(str(SAMPLES / pid / f"{pid}-{SUFFIX[modalities[0]]}.nii.gz"))
    check(mask.shape == (*reference.shape, 3) and np.allclose(affine, reference.affine), f"mask geometry {mask.shape} vs input {reference.shape}")
    check(set(np.unique(mask)) <= {0, 1} and int(mask.sum(axis=-1).max()) <= 1, "mask is not binary with exclusive classes")
    voxels = {c: int(mask[..., i].sum()) for i, c in enumerate(CLASSES)}
    check(sum(voxels.values()) > 0, "empty segmentation")
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / f"{pid}__{label}.nii.gz").write_bytes(nifti)

    status, measurements = api.json("GET", f"/api/v1/jobs/{job_id}/measurements", params={"variant": "adamm"})
    check(status == 200 and all(c in measurements for c in CLASSES), f"measurements: {status}")
    status, exported = api.json("GET", f"/api/v1/jobs/{job_id}/export/json")
    check(status == 200 and exported.get("measurements") == measurements, f"JSON export: {status}")
    axial = int(np.argmax(mask.any(axis=-1).sum(axis=(0, 1))))
    status, sliced = api.json("GET", f"/api/v1/jobs/{job_id}/slices/axial/{axial}", params={"region": "ED", "variant": "adamm"})
    check(status == 200, f"slice: {status} {str(sliced)[:200]}")
    meshes = {}
    for i, c in enumerate(CLASSES):
        status, glb, _ = api.call("GET", f"/api/v1/jobs/{job_id}/mesh/{c}", params={"variant": "adamm", "format": "glb"}, timeout=300)
        meshes[c] = status
        expected = 200 if voxels[c] else 404
        check(status == expected and (expected != 200 or glb[:4] == b"glTF"), f"{c} mesh: {status}, expected {expected}")

    status, refinement = api.json("POST", f"/api/v1/jobs/{job_id}/refinement", timeout=300)
    check(status == 200, f"refinement: {status} {refinement}")
    if status == 200:
        status, refined_nifti, _ = api.call("GET", f"/api/v1/jobs/{job_id}/export/nifti", params={"variant": "refined"})
        check(status == 200 and hashlib.sha256(refined_nifti).hexdigest() == refinement.get("refined_mask_sha256"), "refined export does not match its provenance")
        refined, _ = _mask(refined_nifti)
        check(not np.any(refined.astype(bool) & ~mask.astype(bool)), "refined mask adds voxels the AdaMM mask does not have")

    return {"label": label, "patient": pid, "modalities": modalities, "study_id": study_id, "job_id": job_id,
            "job_seconds_wall": seconds, "adamm_voxels": voxels, "mesh_status": meshes,
            "refinement_voxels": {"before": refinement.get("voxels_before"), "after": refinement.get("voxels_after")} if isinstance(refinement, dict) else None,
            "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--save-masks", type=Path, help="also write each AdaMM mask export here")
    parser.add_argument("--keep", action="store_true", help="keep the studies this test creates")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    args = parser.parse_args()
    api = Api(args.base_url)
    status, page, headers = api.call("GET", "/")
    results = {"base_url": args.base_url, "frontend": {"status": status, "content_type": headers.get("content-type")}, "cases": []}
    for label, pid, modalities in CASES:
        print(f"{label}: {pid} {modalities}", flush=True)
        case = run_case(api, label, pid, modalities, args.save_masks)
        results["cases"].append(case)
        print(json.dumps(case, indent=2), flush=True)
    if not args.keep:
        for case in results["cases"]:
            if case.get("study_id"):
                api.call("DELETE", f"/api/v1/studies/{case['study_id']}")
    failures = [f"{c['label']}: {f}" for c in results["cases"] for f in c["failures"]]
    if status != 200 or not str(headers.get("content-type", "")).startswith("text/html"):
        failures.append(f"frontend not served at /: {status} {headers.get('content-type')}")
    results["all_passed"] = not failures
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("ALL CHECKS PASSED" if not failures else "FAILURES: " + "; ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
