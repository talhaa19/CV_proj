"""OncoScope 3D backend API, versioned under /api/v1/.

Research-only local application -- not a clinically validated diagnostic
device. Every endpoint either does the real work (real inference, real
measurements from real masks) or returns a structured "unavailable" error.
No endpoint fabricates a successful response for functionality that doesn't
exist yet (e.g. whole-body PET/CT -- see /api/v1/system/capabilities).
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from oncoscope.evaluation.tumor_analytics import connected_components, is_axis_aligned, physical_dimensions_mm, spacing_from_affine, total_volume_mm3
from oncoscope.inference.predict import CheckpointRegistry, REQUIRED_MODALITIES, run_inference, save_segmentation_nifti
from oncoscope.storage import db as dbmod
from oncoscope.storage.files import (
    PathTraversalError,
    UnsupportedFileTypeError,
    UploadTooLargeError,
    save_upload,
    study_dir,
)
from oncoscope.visualization.mesh import EmptySegmentationError, extract_mesh, write_glb

@asynccontextmanager
async def _lifespan(app: FastAPI):
    dbmod.init_db()
    _recover_interrupted_jobs()
    yield


def _recover_interrupted_jobs() -> None:
    """Two distinct orphan cases, both meaning "no thread is ever going to
    update this job again," found by actually restarting the server during
    this session's own testing (not hypothetical):
    - 'running': the previous process died mid-inference (killed, crashed).
    - 'queued': the job row was committed but the request handler crashed
      (or the process died) before reaching threading.Thread(...).start() --
      observed for real in this session when a now-fixed bug raised
      NameError inside submit_job's lock, after the commit but before the
      thread was started.
    Either way, mark it failed with a reason that distinguishes the two,
    rather than leaving it stuck forever with no real work happening."""
    session = dbmod.get_session()
    try:
        orphaned_running = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status == "running").all()
        for job in orphaned_running:
            job.status = "failed"
            job.error_detail = "interrupted: server restarted while this job was running"

        orphaned_queued = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status == "queued").all()
        for job in orphaned_queued:
            job.status = "failed"
            job.error_detail = "interrupted: job was queued but never started before the server restarted"

        if orphaned_running or orphaned_queued:
            session.commit()
    finally:
        session.close()


app = FastAPI(title="OncoScope 3D API", version="0.2.0", lifespan=_lifespan)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
CHECKPOINT_PATH = PROJECT_ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
RESEARCH_DIR = PROJECT_ROOT / "artifacts" / "m2b"

REGIONS = ["TC", "WT", "ET"]
REGION_CHANNEL = {"TC": 0, "WT": 1, "ET": 2}

_OBLIQUE_AFFINE_DETAIL = (
    "this study's affine is oblique (rotated/sheared) -- the axial/sagittal/coronal plane "
    "convention, and the per-axis-spacing physical measurements, this API uses assume array "
    "axes map directly onto R/A/S with no rotation, which does not hold here. Real multi-planar "
    "reformation (resampling onto R/A/S-aligned axes first) is not implemented; proceeding "
    "anyway would silently report wrong geometry rather than erroring."
)

_jobs_lock = threading.Lock()


def _checkpoint_available() -> bool:
    return CHECKPOINT_PATH.exists()


# ---------------------------------------------------------------- SYSTEM ----

@app.get("/health")
@app.get("/api/v1/system/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/v1/system/ready")
def readiness() -> dict:
    checks = {
        "database": True,
        "checkpoint": _checkpoint_available(),
        "dataset_manifest": (MANIFEST_DIR / "msd_task01_summary.json").exists(),
    }
    try:
        dbmod.get_session().close()
    except Exception as e:  # noqa: BLE001
        checks["database"] = False
        checks["database_error"] = str(e)
    ready = all(v is True for k, v in checks.items() if isinstance(v, bool))
    return {"ready": ready, "checks": checks}


@app.get("/model-registry")
@app.get("/api/v1/system/model-registry")
def model_registry() -> dict:
    trained_models = []
    if _checkpoint_available():
        manifest = json.loads((MANIFEST_DIR / "checkpoint_manifest.json").read_text())
        trained_models.append(manifest["monai_brats_mri_segmentation"])
    return {
        "baseline_reference": (
            "Myronenko 2018 (arXiv:1810.11654) -- SegResNet backbone via MONAI bundle; "
            "VAE regularization NOT reproduced by the acquired checkpoint, see docs/research/"
        ),
        "missing_modality_reference": "M3AE, AAAI 2023 (arXiv:2303.05302)",
        "pet_ct_reference": "autoPET challenge results, Nature Machine Intelligence 2024 (10.1038/s42256-024-00912-9)",
        "trained_models": trained_models,
        "improved_model_status": "feature-distillation scaffold implemented and gradient-verified; no trained improved checkpoint exists (see docs/handoff/)",
    }


@app.get("/api/v1/system/device")
def device_info() -> dict:
    import torch

    return {
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
    }


@app.get("/api/v1/system/capabilities")
def capabilities() -> dict:
    return {
        "brain_mri_baseline_inference": "available" if _checkpoint_available() else "unavailable: checkpoint not present",
        "brain_mri_improved_inference": "unavailable: no trained improved checkpoint exists",
        "whole_body_pet_ct_inference": "unavailable: no acquired PET/CT data or checkpoint (see docs/research/autopet_acquisition_plan.md)",
        "feature_distillation_training": "unavailable: implementation verified, no training run executed this session",
        "mesh_generation": "available",
        "research_use_only": True,
        "clinically_validated": False,
    }


@app.get("/dataset-summary")
@app.get("/api/v1/system/dataset-summary")
def dataset_summary() -> dict:
    summary_path = MANIFEST_DIR / "msd_task01_summary.json"
    if not summary_path.exists():
        return {"status": "not_available", "detail": f"{summary_path} does not exist yet"}
    return json.loads(summary_path.read_text())


# --------------------------------------------------------------- STUDIES ----

class CreateStudyRequest(BaseModel):
    name: str


@app.post("/api/v1/studies")
def create_study(req: CreateStudyRequest) -> dict:
    session = dbmod.get_session()
    try:
        study = dbmod.Study(name=req.name)
        session.add(study)
        session.commit()
        return {"id": study.id, "name": study.name, "status": study.status, "created_at": study.created_at.isoformat()}
    finally:
        session.close()


@app.get("/api/v1/studies")
def list_studies(limit: int = 50, offset: int = 0) -> dict:
    session = dbmod.get_session()
    try:
        total = session.query(dbmod.Study).count()
        studies = session.query(dbmod.Study).order_by(dbmod.Study.created_at.desc()).offset(offset).limit(limit).all()
        return {
            "total": total,
            "items": [{"id": s.id, "name": s.name, "status": s.status, "created_at": s.created_at.isoformat()} for s in studies],
        }
    finally:
        session.close()


@app.get("/api/v1/studies/{study_id}")
def get_study(study_id: str) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        return {
            "id": study.id,
            "name": study.name,
            "status": study.status,
            "created_at": study.created_at.isoformat(),
            "files": [{"id": f.id, "modality": f.modality, "path": f.relative_path} for f in study.files],
            "jobs": [{"id": j.id, "mode": j.mode, "status": j.status} for j in study.jobs],
        }
    finally:
        session.close()


@app.delete("/api/v1/studies/{study_id}")
def delete_study(study_id: str) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        session.delete(study)
        session.commit()
        import shutil

        d = study_dir(study_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        return {"deleted": study_id}
    finally:
        session.close()


@app.post("/api/v1/studies/{study_id}/upload")
async def upload_scan(study_id: str, modality: str, file: UploadFile) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        if modality not in REQUIRED_MODALITIES and modality != "4D":
            raise HTTPException(status_code=400, detail=f"modality must be one of {REQUIRED_MODALITIES + ['4D']}")
        content = await file.read()
        try:
            dest = save_upload(study_id, file.filename, content)
        except UploadTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except (UnsupportedFileTypeError, PathTraversalError) as e:
            raise HTTPException(status_code=400, detail=str(e))

        import hashlib

        digest = hashlib.sha256(content).hexdigest()
        rel_path = str(dest.relative_to(dbmod.storage_root()))
        sf = dbmod.StudyFile(study_id=study_id, modality=modality, relative_path=rel_path, sha256=digest)
        session.add(sf)
        session.commit()
        return {"file_id": sf.id, "modality": modality, "path": rel_path, "sha256": digest}
    finally:
        session.close()


@app.post("/api/v1/studies/{study_id}/validate")
def validate_study(study_id: str) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        present = {f.modality for f in study.files}
        if "4D" in present:
            missing = []
        else:
            missing = [m for m in REQUIRED_MODALITIES if m not in present]
        study.status = "validated" if not missing else "invalid"
        session.commit()
        return {"study_id": study_id, "status": study.status, "missing_modalities": missing}
    finally:
        session.close()


# -------------------------------------------------------------- INFERENCE ----

class SubmitJobRequest(BaseModel):
    mode: str = "baseline"  # baseline | improved | comparative


def _run_job(job_id: str) -> None:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        job.status = "running"
        job.progress = 0.1
        session.commit()

        study = job.study
        files_by_modality = {f.modality: dbmod.storage_root() / f.relative_path for f in study.files}

        if job.mode == "improved":
            job.status = "failed"
            job.error_detail = "no trained improved checkpoint exists -- see /api/v1/system/capabilities"
            session.commit()
            return
        if job.mode == "comparative":
            job.status = "failed"
            job.error_detail = "comparative mode requires an improved checkpoint, which does not exist yet"
            session.commit()
            return

        if "4D" in files_by_modality:
            result = run_inference(checkpoint_path=CHECKPOINT_PATH, image_path=files_by_modality["4D"])
        else:
            result = run_inference(checkpoint_path=CHECKPOINT_PATH, modality_paths=files_by_modality)

        job.progress = 0.9
        session.commit()

        mask_path = study_dir(study.id) / f"job_{job.id}_mask.nii.gz"
        nib.save(nib.Nifti1Image(result.binary_masks.astype(np.uint8).transpose(1, 2, 3, 0), result.affine), str(mask_path))

        row = dbmod.InferenceResultRow(
            job_id=job.id,
            mask_relative_path=str(mask_path.relative_to(dbmod.storage_root())),
            latency_seconds=result.latency_seconds,
            peak_rss_mb=result.peak_rss_mb,
            device=result.device,
            missing_modalities=",".join(result.missing_modalities),
            tc_voxels=int(result.binary_masks[0].sum()),
            wt_voxels=int(result.binary_masks[1].sum()),
            et_voxels=int(result.binary_masks[2].sum()),
            affine_json=json.dumps(result.affine.tolist()),
        )
        session.add(row)
        job.status = "completed"
        job.progress = 1.0
        job.completed_at = datetime.now(timezone.utc)
        session.commit()
    except Exception as e:  # noqa: BLE001
        job = session.get(dbmod.InferenceJob, job_id)
        job.status = "failed"
        job.error_detail = str(e)
        session.commit()
    finally:
        session.close()


@app.post("/api/v1/studies/{study_id}/jobs")
def submit_job(study_id: str, req: SubmitJobRequest) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        if study.status != "validated":
            raise HTTPException(status_code=400, detail=f"study status is '{study.status}', not 'validated' -- call POST .../validate first")
        if not _checkpoint_available():
            raise HTTPException(status_code=503, detail="no baseline checkpoint acquired -- see docs/research/checkpoint_acquisition_m2b.md")

        with _jobs_lock:
            existing = (
                session.query(dbmod.InferenceJob)
                .filter(dbmod.InferenceJob.study_id == study_id, dbmod.InferenceJob.status.in_(["queued", "running"]))
                .first()
            )
            if existing is not None:
                raise HTTPException(status_code=409, detail=f"job {existing.id} already in flight for this study")

            job = dbmod.InferenceJob(study_id=study_id, mode=req.mode)
            session.add(job)
            session.commit()

        thread = threading.Thread(target=_run_job, args=(job.id,), daemon=True)
        thread.start()
        return {"job_id": job.id, "status": job.status, "mode": job.mode}
    finally:
        session.close()


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        return {"id": job.id, "status": job.status, "progress": job.progress, "mode": job.mode, "error_detail": job.error_detail}
    finally:
        session.close()


@app.get("/api/v1/jobs/{job_id}/result")
def get_job_result(job_id: str) -> dict:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        if job.status != "completed":
            raise HTTPException(status_code=409, detail=f"job status is {job.status}, not completed")
        r = job.result
        return {
            "job_id": job.id,
            "latency_seconds": r.latency_seconds,
            "peak_rss_mb": r.peak_rss_mb,
            "device": r.device,
            "missing_modalities": r.missing_modalities.split(",") if r.missing_modalities else [],
            "voxel_counts": {"TC": r.tc_voxels, "WT": r.wt_voxels, "ET": r.et_voxels},
            "mask_path": r.mask_relative_path,
        }
    finally:
        session.close()


@app.post("/api/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        if job.status != "queued":
            raise HTTPException(status_code=409, detail=f"cannot cancel job in status {job.status} (only 'queued' jobs, since 'running' uses a non-interruptible blocking inference call in this session)")
        job.status = "cancelled"
        session.commit()
        return {"job_id": job.id, "status": job.status}
    finally:
        session.close()


# -------------------------------------------------------------- VIEWER -------

def _load_job_mask(session, job_id: str) -> tuple[np.ndarray, np.ndarray]:
    job = session.get(dbmod.InferenceJob, job_id)
    if job is None or job.result is None:
        raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
    mask_path = dbmod.storage_root() / job.result.mask_relative_path
    img = nib.load(str(mask_path))
    data = np.asarray(img.dataobj)  # (H, W, D, 3) TC/WT/ET
    return data, img.affine


@app.get("/api/v1/jobs/{job_id}/slices/{plane}/{index}")
def get_slice(job_id: str, plane: str, index: int, region: str = "WT") -> dict:
    if plane not in ("axial", "sagittal", "coronal"):
        raise HTTPException(status_code=400, detail="plane must be axial, sagittal, or coronal")
    if region not in REGION_CHANNEL:
        raise HTTPException(status_code=400, detail=f"region must be one of {list(REGION_CHANNEL)}")
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id)
        if not is_axis_aligned(affine):
            raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
        channel = REGION_CHANNEL[region]
        vol = data[..., channel]
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[plane]
        if not (0 <= index < vol.shape[axis]):
            raise HTTPException(status_code=400, detail=f"index {index} out of range [0,{vol.shape[axis]}) for plane {plane}")
        sl = np.take(vol, index, axis=axis)
        png_bytes = _array_to_png_bytes(sl)
        return JSONResponse({"plane": plane, "index": index, "region": region, "shape": list(sl.shape), "png_base64": base64.b64encode(png_bytes).decode()})
    finally:
        session.close()


def _array_to_png_bytes(arr: np.ndarray) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(arr.T, cmap="gray", origin="lower")
    ax.axis("off")
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------- ANALYTICS ----

@app.get("/api/v1/jobs/{job_id}/measurements")
def get_measurements(job_id: str) -> dict:
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id)
        if not is_axis_aligned(affine):
            raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
        spacing = spacing_from_affine(affine)
        voxel_volume = spacing[0] * spacing[1] * spacing[2]
        out = {}
        for region, channel in REGION_CHANNEL.items():
            mask = data[..., channel]
            lesions = connected_components(mask, voxel_volume)
            out[region] = {
                "total_volume_mm3": total_volume_mm3(mask, voxel_volume),
                "lesion_count": len(lesions),
                "lesions": [
                    {
                        "component_index": l.component_index,
                        "voxel_count": l.voxel_count,
                        "volume_mm3": l.volume_mm3,
                        "centroid": l.centroid,
                        "bbox_min": l.bbox_min,
                        "bbox_max": l.bbox_max,
                        "physical_dimensions_mm": physical_dimensions_mm(l.bbox_min, l.bbox_max, spacing),
                    }
                    for l in lesions
                ],
            }
        return out
    finally:
        session.close()


# ------------------------------------------------------------------ MESH -----

@app.get("/api/v1/jobs/{job_id}/mesh/{region}")
def get_mesh(job_id: str, region: str, format: str = "glb") -> FileResponse:
    if region not in REGION_CHANNEL:
        raise HTTPException(status_code=400, detail=f"region must be one of {list(REGION_CHANNEL)}")
    if format != "glb":
        raise HTTPException(status_code=400, detail="only glb export is implemented")
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id)
        if not is_axis_aligned(affine):
            raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
        spacing = spacing_from_affine(affine)
        mask = data[..., REGION_CHANNEL[region]]
        try:
            mesh = extract_mesh(mask, spacing=spacing)
        except EmptySegmentationError:
            raise HTTPException(status_code=404, detail=f"region {region} has no segmented voxels for job {job_id} -- nothing to mesh")
        out_path = dbmod.storage_root() / "meshes" / f"{job_id}_{region}.glb"
        write_glb(mesh, out_path)
        return FileResponse(out_path, media_type="model/gltf-binary", filename=out_path.name)
    finally:
        session.close()


# --------------------------------------------------------------- RESEARCH ---

@app.get("/api/v1/research/robustness-results")
def robustness_results() -> dict:
    json_path = RESEARCH_DIR / "robustness_baseline_results.json"
    if not json_path.exists():
        return {"status": "not_available", "detail": "M2-B robustness experiment has not completed / produced output yet"}
    return json.loads(json_path.read_text())


@app.get("/api/v1/research/model-provenance")
def model_provenance() -> dict:
    manifest_path = MANIFEST_DIR / "checkpoint_manifest.json"
    if not manifest_path.exists():
        return {"status": "not_available"}
    return json.loads(manifest_path.read_text())


# -------------------------------------------------------------- DASHBOARD ----

@app.get("/api/v1/dashboard")
def dashboard() -> dict:
    session = dbmod.get_session()
    try:
        total_studies = session.query(dbmod.Study).count()
        completed = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status == "completed").count()
        pending = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status.in_(["queued", "running"])).count()
        failed = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status == "failed").count()
        recent = (
            session.query(dbmod.InferenceJob)
            .order_by(dbmod.InferenceJob.created_at.desc())
            .limit(10)
            .all()
        )
        return {
            "total_studies": total_studies,
            "completed_analyses": completed,
            "pending_analyses": pending,
            "failed_analyses": failed,
            "available_models": 1 if _checkpoint_available() else 0,
            "supported_tasks": ["brain_mri_baseline_segmentation"],
            "recent_activity": [{"job_id": j.id, "status": j.status, "mode": j.mode, "created_at": j.created_at.isoformat()} for j in recent],
        }
    finally:
        session.close()


# -------------------------------------------------------------- EXPORTS -----

@app.get("/api/v1/jobs/{job_id}/export/nifti")
def export_nifti(job_id: str) -> FileResponse:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None or job.result is None:
            raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
        path = dbmod.storage_root() / job.result.mask_relative_path
        return FileResponse(path, media_type="application/gzip", filename=path.name)
    finally:
        session.close()


@app.get("/api/v1/jobs/{job_id}/export/json")
def export_json(job_id: str) -> dict:
    measurements = get_measurements(job_id)
    result = get_job_result(job_id)
    return {"job": result, "measurements": measurements}


# --------------------------------------------------------- WHOLE-BODY PET/CT

@app.post("/api/v1/whole-body/jobs")
def submit_whole_body_job() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "status": "unavailable",
            "detail": "No PET/CT data or compatible checkpoint has been acquired this session. See docs/research/autopet_acquisition_plan.md for the manual acquisition procedure.",
        },
    )
