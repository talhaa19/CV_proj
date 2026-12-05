"""Read-only raster export from a verified deployed job; never runs inference."""
import gzip
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = "http://127.0.0.1:8000/api/v1"
JOB = "09a55765-1cbc-433f-916f-0b89545d5cb8"
STUDY = "e192d7c6-f983-4562-9498-eb02285f5a54"
OUT = ROOT / "frontend/public/visual-kit/adamm"
(OUT / "hero").mkdir(parents=True, exist_ok=True)

def get(path):
    r = requests.get(BASE + path, timeout=60)
    r.raise_for_status()
    return r

def nifti(content):
    return nib.Nifti1Image.from_bytes(gzip.decompress(content) if content[:2] == b"\x1f\x8b" else content)

result = get(f"/jobs/{JOB}/result").json()
assert result["model_variant"] == "adamm"
study = get(f"/studies/{STUDY}").json()
assert any(j["id"] == JOB for j in study["jobs"])
mask_bytes = get(f"/jobs/{JOB}/export/nifti").content
segmentation = nifti(mask_bytes)
mask = np.asarray(segmentation.dataobj)
assert mask.ndim == 4 and mask.shape[3] == 3
assert np.all(np.sum(mask > 0, axis=3) <= 1)
for i, region in enumerate(["NET", "ED", "ET"]):
    assert int(np.count_nonzero(mask[..., i])) == result["voxel_counts"][region]

volumes = {}
source_hashes = {}
for f in study["files"]:
    content = get(f"/studies/{STUDY}/files/{f['id']}/source").content
    assert hashlib.sha256(content).hexdigest() == f["sha256"]
    image = nifti(content)
    assert image.shape == mask.shape[:3] and np.allclose(image.affine, segmentation.affine)
    volumes[f["modality"]] = np.asarray(image.dataobj, dtype=np.float32)
    source_hashes[f["modality"]] = f["sha256"]

z = int(np.argmax(mask[..., 1].sum(axis=(0, 1))))
colors = np.array([[217, 167, 93], [89, 183, 161], [179, 129, 188]], dtype=np.float32)
def render(volume, index, overlay=False, transparent=False):
    a = np.flipud(volume[:, :, index].T)
    values = a[a > 0]
    lo, hi = np.percentile(values, [1, 99.5])
    gray = np.clip((a-lo)/max(1, hi-lo)*255, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    labeled = np.flipud(mask[:, :, index, :].transpose(1, 0, 2)) > 0
    if overlay:
        for channel in range(3):
            rgb[labeled[..., channel]] = (.45*rgb[labeled[..., channel]] + .55*colors[channel]).astype(np.uint8)
    if transparent:
        alpha = np.where((gray > 6) | labeled.any(axis=2), 255, 0).astype(np.uint8)
        rgb = np.concatenate([rgb, alpha[..., None]], axis=-1)
    return Image.fromarray(rgb).resize((512,512), Image.Resampling.LANCZOS)

for modality, volume in volumes.items():
    render(volume, z).save(OUT/f"modality-{modality}.png")
render(volumes["FLAIR"], z, True).save(OUT/"prediction-overlay.png")
render(volumes["FLAIR"], z, True).save(OUT/"hero-fallback.png")
indices = np.linspace(max(0,z-12), min(mask.shape[2]-1,z+12), 5).astype(int)
for i, index in enumerate(indices):
    render(volumes["FLAIR"], int(index), True, True).save(OUT/"hero"/f"layer-{i:02}.png")

experiments = get("/research/experiments").json()["experiments"]
experiment = next(e for e in experiments if e["results_json_path"].endswith("final_experiment_artifact.json"))
artifact = get(f"/research/experiments/{experiment['id']}/results").json()["results"]
checkpoint = artifact["checkpoint_hashes"]["deployment_student"]["sha256"]
assert checkpoint == "2af90debcf4c2287085e47991c3851fca84d5904cd2872f63e92fcc63fe6d7df", "This exporter is pinned to the verified release job; reverify provenance before changing it."
provenance = {"kind":"prediction", "model_variant":"adamm", "case_id":"BraTS-MET-00090-000", "job_id":JOB, "study_id":STUDY, "checkpoint_sha256":checkpoint, "experiment_id":experiment["id"], "source_sha256":source_hashes, "mask_sha256":hashlib.sha256(mask_bytes).hexdigest(), "shape":list(mask.shape), "affine":segmentation.affine.tolist(), "axial_voxel":z, "hero_axial_voxels":indices.tolist(), "voxel_counts":result["voxel_counts"], "selection":"First frozen validation patient; axial slice with largest predicted ED area. No test patient selected.", "limitation":"ED prediction includes false positives; NET and ET are empty for this case. Actual prediction, not expert annotation. No tumor boundaries enlarged or fabricated.", "display":"Native axial grid, transposed and vertically flipped. Uniform raster resize and artistic glass/color/spacing; not a diagnostic orientation viewer.", "dataset":"Pretreat-MetsToBrain-Masks", "dataset_doi":"10.7937/6be1-r748", "license":"CC BY 4.0"}
(OUT/"provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
manifest = {k:provenance[k] for k in ["kind","model_variant","case_id","job_id","checkpoint_sha256"]}
manifest["voxel_counts"] = result["voxel_counts"]
manifest.update({"provenance_url":"/visual-kit/adamm/provenance.json", "fallback":"/visual-kit/adamm/hero-fallback.png", "textures":[f"/visual-kit/adamm/hero/layer-{i:02}.png" for i in range(5)]})
manifest["comparison"] = {k:manifest[k] for k in ["kind","model_variant","case_id","job_id","checkpoint_sha256","provenance_url"]}
manifest["comparison"].update({"source":"/visual-kit/adamm/modality-FLAIR.png", "overlay":"/visual-kit/adamm/prediction-overlay.png"})
if (OUT/"workstation-preview.png").exists():
    manifest["workstation_preview"] = {k:manifest[k] for k in ["kind","model_variant","case_id","job_id","checkpoint_sha256","provenance_url"]}
    manifest["workstation_preview"]["image"] = "/visual-kit/adamm/workstation-preview.png"
(ROOT/"frontend/public/visual-kit/hero-assets.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps({"job":JOB,"slice":z,"counts":result["voxel_counts"],"output":str(OUT)}))
