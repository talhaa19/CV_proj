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
import logging
import math
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from oncoscope.api.frontend import frontend_dist, frontend_response, is_api_path
from oncoscope.api.limits import InferenceSlots, RequestGuard, pending_job_limit, storage_limit_bytes, storage_usage_bytes
from oncoscope.evaluation.tumor_analytics import connected_components, is_axis_aligned, physical_dimensions_mm, spacing_from_affine, total_volume_mm3
from oncoscope.inference.adamm_predict import run_adamm_inference
from oncoscope.postprocessing.spatial_refinement import SELECTED_CONFIG_PATH as REFINEMENT_SELECTED_CONFIG_PATH
from oncoscope.postprocessing.spatial_refinement import anatomical_foreground, refine_segmentation
from oncoscope.postprocessing.spatial_refinement import load_selected_config as load_selected_refinement_config
from oncoscope.inference.model_registry import improved_checkpoint_metadata_path, is_improved_checkpoint_available, load_improved_model
from oncoscope.inference.predict import (
    CheckpointRegistry,
    IncompatibleModalityGeometryError,
    REQUIRED_MODALITIES,
    _load_separate_modalities,
    run_inference,
    save_segmentation_nifti,
)
from oncoscope.preprocessing.adamm_transforms import PRETREAT_MODALITY_ORDER as ADAMM_REQUIRED_MODALITIES
from oncoscope.preprocessing.adamm_transforms import PRETREAT_MODALITY_SUFFIX
from oncoscope.storage import db as dbmod
from oncoscope.storage.files import (
    MAX_UPLOAD_BYTES,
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


# Deployment-configuration finding (2026-12-05, manual acceptance testing, item 7): this app had
# no CORS policy and no access control of any kind -- fine for same-machine localhost use (the
# frontend dev server's own proxy, or same-origin), but a real gap "before any public exposure"
# (the directive's own words). Both are opt-in via env vars so local/dev behavior is UNCHANGED
# by default (no ONCOSCOPE_API_KEY set == no auth required, matching every test in this repo and
# every prior session's manual testing); see docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md.
_DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173", "http://127.0.0.1:5173",  # Vite dev server
    "http://localhost:4173", "http://127.0.0.1:4173",  # Vite production preview
    "http://localhost:3000", "http://127.0.0.1:3000",
    "https://cv-proj-flame.vercel.app",  # deployed Vercel frontend
)


def _parse_cors_origins(value: str | None) -> list[str]:
    """ONCOSCOPE_CORS_ORIGINS (comma-separated) replaces the defaults. Exact
    origins only: a trailing slash is dropped because browsers never send one
    in the Origin header, so such an entry could never match, and "*" is
    refused so the policy stays an allowlist."""
    if not value:
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [o.strip().rstrip("/") for o in value.split(",") if o.strip()]
    if "*" in origins:
        raise ValueError("ONCOSCOPE_CORS_ORIGINS must list exact origins; '*' is not accepted")
    return origins


_CORS_ORIGINS = _parse_cors_origins(os.environ.get("ONCOSCOPE_CORS_ORIGINS"))


class _OncoScopeAPI(FastAPI):
    """Puts CORS outside every other layer, including the API-key check and
    the JSON 500 handler.

    Live blocker (2026-12-06): CORSMiddleware used to be added before the
    @app.middleware("http") key check, and the middleware registered last
    runs first, so browser preflights got a bare 401 with no CORS headers.
    Now CORSMiddleware answers preflights (OPTIONS with
    Access-Control-Request-Method, which carry header names, never the key)
    before authentication. Actual requests still pass the key check, and
    the 401/404/500 responses keep their CORS headers, so the frontend can
    read the error instead of reporting a CORS failure.

    RequestGuard (body size and request rates, see oncoscope.api.limits) sits
    just inside CORS: its 413 and 429 responses keep CORS headers too, and a
    rejected request never reaches authentication or an endpoint."""

    def build_middleware_stack(self):
        return CORSMiddleware(
            RequestGuard(super().build_middleware_stack()),
            allow_origins=_CORS_ORIGINS,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["X-API-Key", "Content-Type"],
            expose_headers=["Content-Disposition", "X-File-Sha256"],
        )


app = _OncoScopeAPI(title="OncoScope 3D API", version="0.2.0", lifespan=_lifespan)

_logger = logging.getLogger("oncoscope.api")

_API_KEY = os.environ.get("ONCOSCOPE_API_KEY")  # unset (default) => auth disabled, same as before this change
_PUBLIC_PATHS = {"/health", "/api/v1/system/health", "/docs", "/openapi.json", "/redoc"}


@app.middleware("http")
async def _require_api_key_if_configured(request: Request, call_next):
    """No-op unless an operator explicitly sets ONCOSCOPE_API_KEY -- see
    docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md's "Access controls"
    section for when to set it (anything beyond same-machine localhost use).
    Browser preflights never reach this check (see _OncoScopeAPI); an
    OPTIONS request without CORS preflight headers is checked like any other."""
    if _API_KEY is not None and request.url.path not in _PUBLIC_PATHS:
        if request.headers.get("x-api-key") != _API_KEY:
            return JSONResponse(status_code=401, content={"detail": "missing or invalid X-API-Key header"})
    return await call_next(request)


@app.exception_handler(Exception)
async def _structured_500_handler(request, exc: Exception) -> JSONResponse:
    """Manual-acceptance-testing finding (2026-12-05, item 3): an unexpected
    exception inside any endpoint (e.g. the mesh-write TypeError that was
    the root cause of the recurring 500 on job 287a4316...) previously fell
    through to Starlette's own default handler, which returns a bare
    plain-text "Internal Server Error" body -- not something a frontend
    can parse as a structured error. The real traceback is still logged
    server-side (nothing is hidden from operators), but the client now
    always gets a JSON body with a stable shape, same as every other
    error path in this API (HTTPException's {"detail": ...})."""
    _logger.exception("Unhandled exception while serving %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"internal error while serving {request.url.path} -- see server logs for the full traceback"},
    )


@app.exception_handler(404)
async def _not_found_or_frontend(request: Request, exc) -> JSONResponse | FileResponse:
    """With ONCOSCOPE_FRONTEND_DIST set (the portable demo), a GET or HEAD
    that matched no route outside /api/ is the browser asking for the
    frontend: a file from the build, or index.html for a client-side route
    such as /workspace/studies. Every other 404 keeps FastAPI's JSON body:
    an unknown /api/ path, and an endpoint's own "study not found" (a matched
    route leaves "endpoint" in the scope, the router's not-found does not).
    Done here rather than with a catch-all route, which would also turn a
    wrong-method call on an API path from 405 into 404."""
    if "endpoint" not in request.scope and request.method in ("GET", "HEAD") and not is_api_path(request.url.path):
        dist = frontend_dist()
        if dist is not None:
            response = frontend_response(dist, request.url.path)
            if response is not None:
                return response
    return await http_exception_handler(request, exc)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
CHECKPOINT_PATH = PROJECT_ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
RESEARCH_DIR = PROJECT_ROOT / "artifacts" / "m2b"
PRETREAT_SPLITS_PATH = MANIFEST_DIR / "pretreat_metstobrain_masks_splits.json"
PRETREAT_DATASET_VALIDATION_PATH = PROJECT_ROOT / "artifacts" / "adamm_cpu" / "dataset_validation_summary.json"

def _json_safe(obj):
    """Backend-correction directive (2026-12-05, "URGENT -- FINAL EVALUATION
    CSV INTEGRITY CORRECTION", item 12): Python's json.dumps emits bare
    `NaN`/`Infinity`/`-Infinity` tokens by default, which are NOT valid per
    strict JSON (RFC 8259). Confirmed empirically: Starlette's own
    `JSONResponse.render()` calls `json.dumps(..., allow_nan=False)`, so an
    endpoint that returns a dict containing a real `float('nan')` --
    exactly what `aggregate_metric_rows`' *_std keys contain whenever a
    condition has only one sample, and what the real evaluation CSV/JSON
    artifacts genuinely contain -- does not just produce technically-
    invalid JSON, it crashes the request with
    `ValueError: Out of range float values are not JSON compliant`.

    Recursively replaces non-finite floats (NaN, +-Infinity) with `None`
    (valid JSON `null`) everywhere in a response built from externally-
    written JSON/CSV artifacts (the research endpoints below), without
    touching any other value. `None`/`null` is the conventional, strict-
    JSON-safe way to represent "undefined" here -- matching this project's
    own existing `safe_mean`/NaN-exclusion convention for "no defined
    value" elsewhere (oncoscope.evaluation.metrics)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


REGIONS = ["TC", "WT", "ET"]
# AdaMM's NET/ED/ET convention shares the same underlying channel indices (0,1,2) as the legacy
# TC/WT/ET convention -- only the region NAMES differ (ET is literally shared). Extending this one
# dict lets the existing measurements/slice/mesh endpoints accept either convention's region name
# without threading per-job "which model produced this mask" awareness through each endpoint body.
# Known, disclosed limitation (see docs/handoff/ADAMM_FRONTEND_INTEGRATION.md): a caller must still
# know which convention applies to a given job (via InferenceResultRow.model_variant) to request the
# semantically-correct name -- this dict only makes both names mechanically valid, it does not
# resolve the ambiguity of asking for "TC" on a job whose mask is actually NET/ED/ET.
REGION_CHANNEL = {"TC": 0, "WT": 1, "ET": 2, "NET": 0, "ED": 1}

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


# AdaMM deployment checkpoints (directive, 2026-12-05 research realignment -- primary methodology/dataset).
# Exported by oncoscope.models.adamm.deployment once real training produces a checkpoint; see
# docs/handoff/ADAMM_EXECUTION_PROGRESS.md for the training run's live status.
ADAMM_CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints" / "adamm_deployment"
ADAMM_TEACHER_PATH = ADAMM_CHECKPOINT_DIR / "teacher.pt"
ADAMM_STUDENT_PATH = ADAMM_CHECKPOINT_DIR / "student.pt"
ADAMM_LESION_HEAD_PATH = ADAMM_CHECKPOINT_DIR / "lesion_head.pt"
ADAMM_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "adamm_cpu"
# Written by scripts/run_adamm_student_corrected_training.py only at genuine run completion
# (see its final-summary write) -- existence of this file is a real completion signal, not
# inferred from checkpoint presence alone (a probe/interrupted run never writes it).
ADAMM_TRAINING_SUMMARY_PATH = ADAMM_ARTIFACT_DIR / "training_summary_corrected.json"
# Written by scripts/run_adamm_final_delivery.py's comprehensive experiment-registration step
# (backend-correction directive item 6) -- existence of a real, structured evaluation artifact
# with actual measured per-condition Dice numbers, not just a trained-but-unevaluated checkpoint.
ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH = ADAMM_ARTIFACT_DIR / "final_experiment_artifact.json"

_adamm_readiness_cache: dict = {}  # keyed by (student mtime, lesion_head mtime) -> readiness dict


def _adamm_model_readiness() -> dict:
    """Backend-correction directive (2026-12-05, item 4): checkpoint
    EXISTENCE alone was previously treated as sufficient for "the AdaMM
    model is available" everywhere this was checked (model_registry,
    capabilities, the job-submission gate in _run_job) -- an empty, zero-
    byte, or architecture-incompatible file at ADAMM_STUDENT_PATH would
    have been reported exactly the same as a real, loadable checkpoint,
    and a job against it would only fail later, mid-inference, with a far
    less informative error.

    Returns one of three real states, each requiring the one before it:
    - "unavailable": no checkpoint file, or it fails to strictly load into
      the CURRENT AdaMMStudent architecture (catches both a missing file
      and an architecture/config mismatch between what's on disk and what
      this codebase would build today), or contains non-finite tensors.
    - "trained": the checkpoint loads cleanly AND
      scripts/run_adamm_student_corrected_training.py's own completion
      summary exists -- i.e. a full corrected training run actually
      finished (not just an exported mid-run checkpoint).
    - "evaluated": "trained", AND a real structured evaluation artifact
      (per-condition Dice, not just a training-loss summary) was
      registered by the final-delivery pipeline -- see
      ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH and
      scripts/run_adamm_final_delivery.py's registration step.

    Cached by (student mtime, lesion_head mtime) so routes polled every
    30s by the frontend (readiness, capabilities) don't re-deserialize the
    checkpoint on every single poll -- a correctness no-op since any
    change to the file (a redeploy) changes its mtime and invalidates the
    cache, but keeps this cheap to poll while the corrected training run
    is still occupying the CPU.
    """
    if not ADAMM_STUDENT_PATH.exists():
        return {"state": "unavailable", "detail": "no AdaMM student checkpoint exported to the deployment path yet"}

    cache_key = (ADAMM_STUDENT_PATH.stat().st_mtime_ns, ADAMM_LESION_HEAD_PATH.stat().st_mtime_ns if ADAMM_LESION_HEAD_PATH.exists() else None)
    if cache_key in _adamm_readiness_cache:
        return _adamm_readiness_cache[cache_key]

    import torch

    from oncoscope.models.adamm.lgrm import N_LESION_TYPES
    from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent

    try:
        state_dict = torch.load(ADAMM_STUDENT_PATH, map_location="cpu", weights_only=True)
        probe = AdaMMStudent(AdaMMConfig(out_channels=N_LESION_TYPES))
        result = probe.load_state_dict(state_dict, strict=True)
        if result.missing_keys or result.unexpected_keys:
            readiness = {"state": "unavailable", "detail": f"checkpoint is incompatible with the current AdaMMStudent architecture: missing={result.missing_keys} unexpected={result.unexpected_keys}"}
            _adamm_readiness_cache[cache_key] = readiness
            return readiness
        n_nonfinite = sum(1 for v in state_dict.values() if torch.is_tensor(v) and not torch.isfinite(v).all())
        if n_nonfinite:
            readiness = {"state": "unavailable", "detail": f"checkpoint has {n_nonfinite} non-finite (NaN/Inf) tensors"}
            _adamm_readiness_cache[cache_key] = readiness
            return readiness
    except Exception as e:  # noqa: BLE001
        readiness = {"state": "unavailable", "detail": f"checkpoint failed to load: {e}"}
        _adamm_readiness_cache[cache_key] = readiness
        return readiness

    state = "available"
    if ADAMM_TRAINING_SUMMARY_PATH.exists():
        state = "trained"
        if ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH.exists():
            state = "evaluated"
    readiness = {
        "state": state,
        "detail": f"checkpoint architecture-verified ({len(state_dict)} tensors, all finite)",
        "training_summary_available": ADAMM_TRAINING_SUMMARY_PATH.exists(),
        "evaluation_artifact_available": ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH.exists(),
    }
    _adamm_readiness_cache[cache_key] = readiness
    return readiness


def _adamm_student_available() -> bool:
    return _adamm_model_readiness()["state"] != "unavailable"


# ---------------------------------------------------------------- SYSTEM ----

@app.get("/health")
@app.get("/api/v1/system/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/v1/system/ready")
def readiness() -> dict:
    """Manual-acceptance-testing finding (2026-12-05, item 5): the overall
    `ready` flag was computed as all(...) over ONLY legacy-MSD checks
    (database, the legacy SegResNet checkpoint, and the legacy MSD dataset
    manifest) -- a deployment with AdaMM (the primary, instructor-approved
    methodology) fully trained and evaluated, but with the legacy MSD
    checkpoint/manifest never downloaded, was reported globally "not
    ready" even though its primary functionality works fine. `adamm_model`
    now reports AdaMM's own readiness directly (see
    _adamm_model_readiness, which never touches any MSD path); `ready` is
    true whenever the database works AND at least one real inference
    pipeline -- primary (AdaMM) or legacy -- is actually available. The
    legacy checks are still reported for visibility, they just no longer
    make primary-methodology readiness depend on legacy MSD artifacts."""
    checks = {
        "database": True,
        "adamm_model": _adamm_model_readiness()["state"] != "unavailable",
        "checkpoint": _checkpoint_available(),  # legacy MSD/SegResNet -- informational, does not alone gate `ready`
        "dataset_manifest": (MANIFEST_DIR / "msd_task01_summary.json").exists(),  # legacy -- informational only
    }
    try:
        dbmod.get_session().close()
    except Exception as e:  # noqa: BLE001
        checks["database"] = False
        checks["database_error"] = str(e)
    ready = checks["database"] and (checks["adamm_model"] or checks["checkpoint"])
    return {"ready": ready, "checks": checks}


@app.get("/model-registry")
@app.get("/api/v1/system/model-registry")
def model_registry() -> dict:
    trained_models = []
    if _checkpoint_available():
        manifest = json.loads((MANIFEST_DIR / "checkpoint_manifest.json").read_text())
        trained_models.append(manifest["monai_brats_mri_segmentation"])
    if is_improved_checkpoint_available():
        improved_status = "trained checkpoint imported and loadable"
        improved_metadata = json.loads(improved_checkpoint_metadata_path().read_text()) if improved_checkpoint_metadata_path().exists() else {}
        trained_models.append({"name": "distilled_missing_modality_student", **improved_metadata})
    else:
        improved_status = "feature-distillation scaffold implemented and gradient-verified; no trained improved checkpoint imported yet (see docs/handoff/ and scripts/import_gpu_results.py)"
    # Backend-correction directive (2026-12-05, item 4): replaced a plain
    # exists()-based message with the real, verified readiness state
    # (unavailable/available/trained/evaluated -- see _adamm_model_readiness's
    # docstring). "status" keeps a human-readable summary; "readiness" exposes
    # the structured state/detail directly for any caller that wants it.
    readiness = _adamm_model_readiness()
    adamm_status_by_state = {
        "unavailable": f"not yet available -- {readiness['detail']}",
        "available": f"deployment checkpoint imported and architecture-verified, but not yet confirmed to come from a completed corrected training run ({readiness['detail']})",
        "trained": f"deployment checkpoint imported from a completed corrected training run, not yet evaluated ({readiness['detail']})",
        "evaluated": f"deployment checkpoint imported, trained, and evaluated with a registered results artifact ({readiness['detail']})",
    }
    adamm_status = adamm_status_by_state[readiness["state"]]
    return {
        "primary_methodology": {
            "paper": "Zhu, Chen, Chen, Jiang, Zhou, Wang, Qin, Wang, Tian, \"No Modality Left Behind: Adapting to Missing "
            "Modalities via Knowledge Distillation for Brain Tumor Segmentation\" (AdaMM), Medical Image Analysis 112, "
            "Article 104108 (2026). DOI: 10.1016/j.media.2026.104108",
            "architecture": "GARM (graph-guided adaptive refinement) + BBDM (bi-bottleneck distillation) + LGRM "
            "(lesion-presence-guided reliability), re-implemented from the paper's equations -- see "
            "docs/research/adamm_traceability.md",
            "dataset": "Pretreat-MetsToBrain-Masks (TCIA, DOI 10.7937/6be1-r748), the same dataset the paper evaluates on",
            "status": adamm_status,
            "readiness": readiness,
            "instructor_approved": True,
            "approved_date": "2026-12-05",
        },
        "legacy_reference_models": (
            "Myronenko 2018 (arXiv:1810.11654) SegResNet -- VAE regularization NOT reproduced by the acquired "
            "checkpoint, see docs/research/ -- + M3AE (arXiv:2303.05302) missing-modality distillation -- the "
            "project's own earlier, non-instructor-assigned picks (M1-M2-C), retained as historical evidence only, NOT "
            "AdaMM reproduction. See docs/research/00_registry.md."
        ),
        "pet_ct_reference": "autoPET challenge results, Nature Machine Intelligence 2024 (10.1038/s42256-024-00912-9)",
        "trained_models": trained_models,
        "improved_model_status": improved_status,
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
    # NOTE for any future editor: "adamm_inference" must keep returning the exact literal
    # string "available" (not a richer state string) when ready -- the frontend's new-analysis
    # page gates automatic AdaMM-mode enablement on that exact value (see
    # docs/handoff/FINAL_FRONTEND_VERIFICATION.md's "Model-readiness behavior" section). The
    # finer-grained available/trained/evaluated distinction (backend-correction directive item
    # 4) is exposed additively via "adamm_inference_state" instead of changing this value.
    adamm_readiness = _adamm_model_readiness()
    return {
        "adamm_inference": "available" if adamm_readiness["state"] != "unavailable" else f"unavailable: {adamm_readiness['detail']} (primary methodology -- see docs/handoff/ADAMM_EXECUTION_PROGRESS.md)",
        "adamm_inference_state": adamm_readiness["state"],
        "brain_mri_baseline_inference": "available (legacy)" if _checkpoint_available() else "unavailable: checkpoint not present",
        "brain_mri_improved_inference": "available (legacy)" if is_improved_checkpoint_available() else "unavailable: no trained improved checkpoint imported (see scripts/import_gpu_results.py)",
        "whole_body_pet_ct_inference": "unavailable: no acquired PET/CT data or checkpoint (see docs/research/autopet_acquisition_plan.md)",
        "feature_distillation_training": "unavailable: implementation verified, no training run executed this session",
        "mesh_generation": "available",
        "spatial_refinement": "available" if REFINEMENT_SELECTED_CONFIG_PATH.exists() else "unavailable: not calibrated yet (scripts/run_spatial_refinement_evaluation.py validate)",
        "research_use_only": True,
        "clinically_validated": False,
    }


def _primary_dataset_adamm_provenance() -> dict:
    """Backend-correction directive (2026-12-05, item 5): real
    Pretreat-MetsToBrain-Masks dataset info, frozen split, and AdaMM
    checkpoint/training provenance -- previously dataset-summary,
    robustness-results and model-provenance only ever served historical MSD
    Task01 artifacts (see docs/handoff/FINAL_FRONTEND_VERIFICATION.md,
    backend limitation #3), even though AdaMM (the primary, instructor-
    approved methodology) trains on a completely different dataset. This is
    additive everywhere it's used -- it never replaces or renames the
    existing MSD fields those three endpoints already return, to avoid
    breaking frontend code that reads them (e.g. frontend/src/research.tsx's
    `dataset.data?.patient_count`, which is explicitly scoped there under
    "Historical MSD / SegResNet experiments")."""
    info: dict = {
        "dataset": "Pretreat-MetsToBrain-Masks (TCIA, DOI 10.7937/6be1-r748)",
        "paper": "Zhu et al., \"No Modality Left Behind\" (AdaMM), Medical Image Analysis 112, 104108 (2026)",
    }
    if PRETREAT_DATASET_VALIDATION_PATH.exists():
        validation = json.loads(PRETREAT_DATASET_VALIDATION_PATH.read_text())
        info["dataset_validation"] = validation
        info["frozen_split_counts"] = validation.get("split_counts")
        info["frozen_split_hash"] = validation.get("split_hash")
    else:
        info["dataset_validation"] = {"status": "not_available", "detail": f"{PRETREAT_DATASET_VALIDATION_PATH} does not exist yet"}
    if PRETREAT_SPLITS_PATH.exists():
        split = json.loads(PRETREAT_SPLITS_PATH.read_text()).get("split", {})
        info["frozen_split_patient_counts"] = {k: len(v) for k, v in split.items()}
    readiness = _adamm_model_readiness()
    checkpoint_provenance = {"state": readiness["state"], "detail": readiness["detail"]}
    if readiness["state"] != "unavailable":
        import hashlib

        checkpoint_provenance["student_checkpoint_sha256"] = hashlib.sha256(ADAMM_STUDENT_PATH.read_bytes()).hexdigest()
    checkpoint_provenance["training_summary_available"] = ADAMM_TRAINING_SUMMARY_PATH.exists()
    if ADAMM_TRAINING_SUMMARY_PATH.exists():
        checkpoint_provenance["training_summary"] = json.loads(ADAMM_TRAINING_SUMMARY_PATH.read_text())
    checkpoint_provenance["evaluation_artifact_available"] = ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH.exists()
    info["checkpoint_provenance"] = checkpoint_provenance
    return info


@app.get("/dataset-summary")
@app.get("/api/v1/system/dataset-summary")
def dataset_summary() -> dict:
    summary_path = MANIFEST_DIR / "msd_task01_summary.json"
    if not summary_path.exists():
        summary = {"status": "not_available", "detail": f"{summary_path} does not exist yet"}
    else:
        summary = json.loads(summary_path.read_text())
    summary = dict(summary)
    summary["historical_note"] = (
        "The fields above (patient_count, etc.) describe the historical MSD Task01 dataset, used "
        "only by the legacy SegResNet/distillation track. See primary_dataset_pretreat_metstobrain_masks "
        "for the primary AdaMM methodology's real dataset, frozen split, and checkpoint provenance."
    )
    summary["primary_dataset_pretreat_metstobrain_masks"] = _primary_dataset_adamm_provenance()
    return _json_safe(summary)


# --------------------------------------------------------------- STUDIES ----

class CreateStudyRequest(BaseModel):
    name: str = Field(max_length=200)
    pipeline: str | None = None  # "legacy" | "adamm" | None (unset -- /validate infers it from uploaded modality names)


@app.post("/api/v1/studies")
def create_study(req: CreateStudyRequest) -> dict:
    if req.pipeline is not None and req.pipeline not in ("legacy", "adamm"):
        raise HTTPException(status_code=400, detail="pipeline must be 'legacy', 'adamm', or omitted")
    session = dbmod.get_session()
    try:
        study = dbmod.Study(name=req.name, pipeline=req.pipeline)
        session.add(study)
        session.commit()
        return {"id": study.id, "name": study.name, "status": study.status, "pipeline": study.pipeline, "created_at": study.created_at.isoformat()}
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
            "pipeline": study.pipeline,
            "created_at": study.created_at.isoformat(),
            # sha256 added (2026-12-05, backend-correction directive item 3): the frontend's
            # existing source-attachment flow (frontend/src/anatomy.tsx) already compares an
            # "expected" hash against a user-attached file's own computed hash, but had no
            # backend-supplied expected value to compare against -- it fell back to "backend
            # hash unavailable" every time. This is that value: sha256 was already computed
            # and stored at upload time (see upload_scan), just never exposed here before.
            "files": [{"id": f.id, "modality": f.modality, "path": f.relative_path, "sha256": f.sha256} for f in study.files],
            "jobs": [{"id": j.id, "mode": j.mode, "status": j.status} for j in study.jobs],
        }
    finally:
        session.close()


@app.get("/api/v1/studies/{study_id}/files/{file_id}/source")
def get_study_file_source(study_id: str, file_id: str) -> FileResponse:
    """Backend-correction directive (2026-12-05, item 3): genuine historical
    MRI source retrieval. Previously there was no way to fetch the actual
    original uploaded volume back from the server at all -- the frontend's
    source-attachment control (frontend/src/anatomy.tsx) could only verify a
    file the OPERATOR manually re-selected from their own disk, with no
    backend-confirmed identity or geometry to check it against (see
    docs/handoff/FINAL_FRONTEND_VERIFICATION.md, backend limitation #6).

    Safety, deliberately NOT just "serve relative_path":
    - file_id must belong to study_id (a file_id from a DIFFERENT study is
      rejected with 404, not silently served -- file_id alone is not treated
      as sufficient authorization).
    - the resolved path is re-verified to actually live under storage_root()
      before FileResponse ever touches it, even though relative_path was
      already sanitized once at upload time (oncoscope.storage.files.save_upload
      raises PathTraversalError on write) -- this is a second, independent
      check at read time rather than trusting that invariant never regresses.
    - the caller never supplies or sees a filesystem path, only the opaque
      study_id/file_id the API itself issued at upload time.
    """
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        sf = next((f for f in study.files if f.id == file_id), None)
        if sf is None:
            raise HTTPException(status_code=404, detail=f"file {file_id} not found on study {study_id}")
        resolved = (dbmod.storage_root() / sf.relative_path).resolve()
        storage_root_resolved = dbmod.storage_root().resolve()
        if storage_root_resolved not in resolved.parents and resolved != storage_root_resolved:
            raise HTTPException(status_code=400, detail="stored path escapes storage root -- refusing to serve")
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail=f"stored file for {file_id} is missing on disk")
        return FileResponse(resolved, media_type="application/gzip", filename=f"{sf.modality}.nii.gz", headers={"X-File-Sha256": sf.sha256 or ""})
    finally:
        session.close()


@app.delete("/api/v1/studies/{study_id}")
def delete_study(study_id: str) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        job_ids = [job.id for job in study.jobs]
        session.delete(study)
        session.commit()
        import shutil

        d = study_dir(study_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        # The jobs' cached meshes are kept outside the study folder, in
        # storage/meshes, so they go by name. Like the folder above, a file
        # another request still has open is left behind rather than failing
        # a delete the database has already committed.
        for job_id in job_ids:
            for region in REGION_CHANNEL:
                for variant in _MASK_VARIANTS:
                    try:
                        _mesh_cache_path(job_id, region, variant).unlink(missing_ok=True)
                    except OSError:
                        pass
        return {"deleted": study_id}
    finally:
        session.close()


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Audit-correction (M2-C, confirmed finding #10): reads in bounded
    chunks and aborts as soon as the cumulative size exceeds max_bytes,
    instead of buffering the entire file into memory first and only then
    checking the limit (the previous `await file.read()` followed by a
    size check inside save_upload) -- a large or hostile upload previously
    had to be fully read into process memory before the 413 was ever
    raised, which defeats the purpose of having a size limit at all."""
    chunk_size = 1 << 20  # 1MB
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise UploadTooLargeError(f"upload exceeds {max_bytes} byte limit (aborted after reading {total} bytes, before buffering the rest)")
        chunks.append(chunk)
    return b"".join(chunks)


# Legacy MSD modality names that have a direct AdaMM-naming equivalent (see
# oncoscope.preprocessing.transforms.MSD_BRAIN_MODALITY_ORDER /
# oncoscope.preprocessing.adamm_transforms.PRETREAT_MODALITY_ORDER). "FLAIR"
# is spelled identically in both conventions and is therefore its own alias.
_LEGACY_TO_ADAMM_MODALITY = {"T1w": "T1", "T1gd": "T1Gd", "T2w": "T2", "FLAIR": "FLAIR"}
# Reverse of PRETREAT_MODALITY_SUFFIX: a recognizable BraTS-MET filename
# token -> the AdaMM modality it actually names.
_BRATS_SUFFIX_TO_MODALITY = {suffix: modality for modality, suffix in PRETREAT_MODALITY_SUFFIX.items()}


def _detect_contradictory_brats_filename_modality(filename: str, declared_modality: str) -> str | None:
    """Manual-acceptance-testing finding (2026-12-05): nothing validated that
    an uploaded file's own BraTS-MET filename (t1n/t1c/t2w/t2f, see
    PRETREAT_MODALITY_SUFFIX's docstring) agreed with the `modality` the
    caller declared for it -- a file named "..._t1c.nii.gz" (post-contrast
    T1Gd) could be uploaded and silently accepted as plain "T1", corrupting
    the study's modality assignment without any error. Matches a BraTS
    suffix only as a whole '.'/'_'/'-'-delimited filename segment (never a
    bare substring), so an unrelated filename that happens to contain
    "t2w"-like characters is never misflagged. Returns the real,
    filename-indicated AdaMM modality if it recognizably contradicts
    `declared_modality` (after normalizing any legacy MSD name to its AdaMM
    equivalent), else None (no recognizable suffix, or it agrees)."""
    tokens = re.split(r"[._-]", filename.lower())
    detected = next((_BRATS_SUFFIX_TO_MODALITY[t] for t in tokens if t in _BRATS_SUFFIX_TO_MODALITY), None)
    if detected is None:
        return None
    declared_as_adamm = _LEGACY_TO_ADAMM_MODALITY.get(declared_modality, declared_modality)
    return detected if detected != declared_as_adamm else None


@app.post("/api/v1/studies/{study_id}/upload")
async def upload_scan(study_id: str, modality: str, file: UploadFile) -> dict:
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        # Real bug found and fixed (2026-12-05, same audit that fixed validate_study's
        # AdaMM-blindness): this whitelist only ever accepted the legacy MSD modality names.
        # An AdaMM-named upload (T1/T1Gd/T2/FLAIR) was rejected with a 400 right here, before
        # validate_study's own dual-convention fix ever got a chance to run -- the AdaMM upload
        # workflow was blocked end-to-end despite /validate already handling both conventions.
        allowed = set(REQUIRED_MODALITIES) | set(ADAMM_REQUIRED_MODALITIES) | {"4D"}
        if modality not in allowed:
            raise HTTPException(status_code=400, detail=f"modality must be one of {sorted(allowed)}")
        contradiction = _detect_contradictory_brats_filename_modality(file.filename or "", modality)
        if contradiction is not None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"filename '{file.filename}' is a recognizable BraTS-MET name for modality "
                    f"'{contradiction}', which contradicts the declared modality '{modality}' -- "
                    "refusing a contradictory assignment"
                ),
            )
        storage_limit = storage_limit_bytes()
        if storage_limit is not None:
            used = storage_usage_bytes(dbmod.storage_root())
            if used + (file.size or 0) > storage_limit:
                raise HTTPException(
                    status_code=507,
                    detail=f"server storage is full ({used} of {storage_limit} bytes used); delete a study before uploading more",
                )
        try:
            content = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
        except UploadTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))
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
    """Real finding (not assumed): this previously only recognized the
    legacy MSD modality names (FLAIR/T1w/T1gd/T2w) -- a study uploaded with
    AdaMM's own names (T1/T1Gd/T2/FLAIR, see
    oncoscope.preprocessing.adamm_transforms.PRETREAT_MODALITY_ORDER) would
    be reported as missing every modality, even with all four files
    present.

    Directive follow-up (2026-12-05, "PREPARE FINAL DELIVERY"): `Study.pipeline`
    now exists (nullable) specifically to eliminate the ambiguity this
    function otherwise has to infer -- a study using only "FLAIR" (valid in
    both conventions) used to tie, and the tie-break favored legacy. If the
    study was created with an explicit `pipeline`, that is now used directly
    and no inference happens. If `pipeline` is unset (None -- any study
    created before this column existed, or one the caller didn't specify),
    the original inference heuristic still applies, checked in priority
    order: AdaMM first, since it's the primary methodology; if neither
    convention's modality set is complete, reports against whichever has
    fewer missing entries (strict `<`, ties favor legacy, same as before)."""
    session = dbmod.get_session()
    try:
        study = session.get(dbmod.Study, study_id)
        if study is None:
            raise HTTPException(status_code=404, detail=f"study {study_id} not found")
        present = {f.modality for f in study.files}
        if "4D" in present:
            missing = []
            resolved_pipeline = "legacy"
        elif study.pipeline == "adamm":
            missing = [m for m in ADAMM_REQUIRED_MODALITIES if m not in present]
            resolved_pipeline = "adamm"
        elif study.pipeline == "legacy":
            missing = [m for m in REQUIRED_MODALITIES if m not in present]
            resolved_pipeline = "legacy"
        else:
            adamm_missing = [m for m in ADAMM_REQUIRED_MODALITIES if m not in present]
            legacy_missing = [m for m in REQUIRED_MODALITIES if m not in present]
            if len(adamm_missing) < len(legacy_missing):
                missing, resolved_pipeline = adamm_missing, "adamm"
            else:
                missing, resolved_pipeline = legacy_missing, "legacy"

        error_detail = None
        if resolved_pipeline == "adamm" and "4D" not in present:
            # Backend-correction directive (2026-12-05, "FINAL ADAMM BACKEND INTEGRATION
            # CLOSURE", item 1 -- CRITICAL): AdaMM's entire reason for existing is running on
            # an INCOMPLETE modality set (its Adapter Bank is trained on all 15 nonempty
            # T1/T1Gd/T2/FLAIR combinations, see oncoscope.models.adamm.backbone -- see also
            # the corrected training run's balanced-combination sampling in
            # oncoscope.models.adamm.combination_sampling). The legacy strict-completeness
            # rule below (`not missing`) was being applied to AdaMM studies too, so any
            # upload short of all four modalities was rejected before AdaMM inference ever
            # got a chance to run its missing-modality path -- the exact gap confirmed by
            # Codex's frontend verification (docs/handoff/FINAL_FRONTEND_VERIFICATION.md,
            # "Model-readiness behavior and backend dependencies", limitation #1).
            # Only an EMPTY combination (every one of T1/T1Gd/T2/FLAIR missing) is rejected
            # on completeness grounds; anything else must still pass a real geometry/file
            # check (same cross-modality shape/affine/finite-value verification
            # run_adamm_inference itself relies on, via the shared
            # oncoscope.inference.predict._load_separate_modalities helper) before being
            # accepted -- this is cheap I/O-only validation, not model inference, so it is
            # safe to run even while the corrected student training occupies the CPU.
            if len(missing) == len(ADAMM_REQUIRED_MODALITIES):
                status = "invalid"
                error_detail = "no AdaMM-recognized modality (T1/T1Gd/T2/FLAIR) uploaded -- at least one is required"
            else:
                present_files = {
                    f.modality: dbmod.storage_root() / f.relative_path
                    for f in study.files
                    if f.modality in ADAMM_REQUIRED_MODALITIES
                }
                try:
                    _load_separate_modalities(present_files)
                    status = "validated"
                except IncompatibleModalityGeometryError as e:
                    status = "invalid"
                    error_detail = str(e)
                except Exception as e:  # noqa: BLE001 -- any parse failure (bad gzip, truncated file,
                    # unrecognized format, missing file...) is this study's data being invalid, not a
                    # server error; nibabel raises several different exception types for these, and a
                    # malformed upload must never 500 the request.
                    status = "invalid"
                    error_detail = f"malformed modality file: {e}"
        else:
            status = "validated" if not missing else "invalid"

        study.status = status
        session.commit()
        response = {"study_id": study_id, "status": study.status, "missing_modalities": missing, "resolved_pipeline": resolved_pipeline}
        if error_detail is not None:
            response["error_detail"] = error_detail
        return response
    finally:
        session.close()


# -------------------------------------------------------------- INFERENCE ----

class SubmitJobRequest(BaseModel):
    mode: str = "baseline"  # baseline | improved | comparative | adamm (primary methodology)


_inference_slots = InferenceSlots()


def _run_job(job_id: str) -> None:
    """Runs on the job's own thread: waits for an inference slot (see
    oncoscope.api.limits.InferenceSlots), with the job still "queued", then
    runs it."""
    with _inference_slots.slot():
        _run_job_in_slot(job_id)


def _run_job_in_slot(job_id: str) -> None:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None or job.status != "queued":
            return  # cancelled while it waited for a slot
        job.status = "running"
        job.progress = 0.1
        session.commit()

        study = job.study
        files_by_modality = {f.modality: dbmod.storage_root() / f.relative_path for f in study.files}

        if job.mode in ("improved", "comparative") and not is_improved_checkpoint_available():
            job.status = "failed"
            job.error_detail = (
                "no trained improved checkpoint imported -- see /api/v1/system/capabilities "
                "and scripts/import_gpu_results.py"
            )
            session.commit()
            return

        if job.mode == "adamm" and not _adamm_student_available():
            job.status = "failed"
            job.error_detail = (
                "no trained AdaMM checkpoint registered yet -- see /api/v1/system/capabilities "
                "and docs/handoff/ADAMM_EXECUTION_PROGRESS.md for live training status"
            )
            session.commit()
            return

        image_kwargs = {"image_path": files_by_modality["4D"]} if "4D" in files_by_modality else {"modality_paths": files_by_modality}

        if job.mode == "adamm":
            # AdaMM never ships as a single 4D file for this dataset -- always separate modality
            # files, keyed by this pipeline's own T1/T1Gd/T2/FLAIR names (see
            # oncoscope.preprocessing.adamm_transforms.PRETREAT_MODALITY_ORDER and
            # docs/handoff/ADAMM_FRONTEND_INTEGRATION.md's upload-labeling guidance for Codex).
            result = run_adamm_inference(
                checkpoint_path=ADAMM_STUDENT_PATH,
                modality_paths=files_by_modality,
                lesion_checkpoint_path=ADAMM_LESION_HEAD_PATH if ADAMM_LESION_HEAD_PATH.exists() else None,
            )
        elif job.mode == "baseline":
            result = run_inference(checkpoint_path=CHECKPOINT_PATH, **image_kwargs)
        elif job.mode == "improved":
            result = run_inference(model=load_improved_model(), **image_kwargs)
        elif job.mode == "comparative":
            # Both real inferences, same input -- the persisted mask/measurements are the
            # improved model's (consistent with "improved" mode, same row shape); the baseline
            # comparison is summarized into comparison_json rather than a second persisted mask,
            # to avoid a bigger one-job-two-masks schema change for a comparison that's cheap to
            # recompute from either mask on demand.
            baseline_result = run_inference(checkpoint_path=CHECKPOINT_PATH, **image_kwargs)
            result = run_inference(model=load_improved_model(), **image_kwargs)
            comparison = {
                "baseline_voxels": {r: int(baseline_result.binary_masks[i].sum()) for i, r in enumerate(("TC", "WT", "ET"))},
                "improved_voxels": {r: int(result.binary_masks[i].sum()) for i, r in enumerate(("TC", "WT", "ET"))},
                "baseline_latency_seconds": baseline_result.latency_seconds,
                "improved_latency_seconds": result.latency_seconds,
            }
        else:
            job.status = "failed"
            job.error_detail = f"unknown mode: {job.mode!r}"
            session.commit()
            return

        job.progress = 0.9
        session.commit()

        mask_path = study_dir(study.id) / f"job_{job.id}_mask.nii.gz"
        nib.save(nib.Nifti1Image(result.binary_masks.astype(np.uint8).transpose(1, 2, 3, 0), result.affine), str(mask_path))

        # Audit-correction (M2-C, confirmed finding #11): persist the baseline mask too for
        # comparative jobs (previously only its voxel counts survived, in comparison_json) --
        # the frontend can now address either variant's slice/overlay/measurements/mesh without
        # rerunning baseline inference itself.
        baseline_mask_relative_path = None
        if job.mode == "comparative":
            baseline_mask_path = study_dir(study.id) / f"job_{job.id}_baseline_mask.nii.gz"
            nib.save(nib.Nifti1Image(baseline_result.binary_masks.astype(np.uint8).transpose(1, 2, 3, 0), baseline_result.affine), str(baseline_mask_path))
            baseline_mask_relative_path = str(baseline_mask_path.relative_to(dbmod.storage_root()))

        is_adamm = job.mode == "adamm"
        row_kwargs = dict(
            job_id=job.id,
            mask_relative_path=str(mask_path.relative_to(dbmod.storage_root())),
            baseline_mask_relative_path=baseline_mask_relative_path,
            latency_seconds=result.latency_seconds,
            peak_rss_mb=getattr(result, "peak_rss_mb", None),  # AdaMMInferenceResult doesn't track this (yet)
            device=result.device,
            missing_modalities=",".join(result.missing_modalities),
            model_variant="adamm" if is_adamm else "legacy",
            affine_json=json.dumps(result.affine.tolist()),
            comparison_json=json.dumps(comparison) if job.mode == "comparative" else None,
        )
        if is_adamm:
            row_kwargs.update(net_voxels=int(result.binary_masks[0].sum()), ed_voxels=int(result.binary_masks[1].sum()), et_voxels=int(result.binary_masks[2].sum()))
        else:
            row_kwargs.update(tc_voxels=int(result.binary_masks[0].sum()), wt_voxels=int(result.binary_masks[1].sum()), et_voxels=int(result.binary_masks[2].sum()))
        row = dbmod.InferenceResultRow(**row_kwargs)
        session.add(row)

        if is_axis_aligned(result.affine):
            spacing = spacing_from_affine(result.affine)
            voxel_volume = spacing[0] * spacing[1] * spacing[2]
            region_channels = {"NET": 0, "ED": 1, "ET": 2} if is_adamm else {"TC": 0, "WT": 1, "ET": 2}
            for region, channel in region_channels.items():
                for lesion in connected_components(result.binary_masks[channel], voxel_volume):
                    session.add(dbmod.Lesion(
                        job_id=job.id, region=region, component_index=lesion.component_index,
                        voxel_count=lesion.voxel_count, volume_mm3=lesion.volume_mm3,
                        centroid_x=lesion.centroid[0], centroid_y=lesion.centroid[1], centroid_z=lesion.centroid[2],
                        bbox_min_x=lesion.bbox_min[0], bbox_min_y=lesion.bbox_min[1], bbox_min_z=lesion.bbox_min[2],
                        bbox_max_x=lesion.bbox_max[0], bbox_max_y=lesion.bbox_max[1], bbox_max_z=lesion.bbox_max[2],
                    ))
        # An oblique affine is skipped here (not an error -- the job itself still succeeded;
        # get_measurements/get_mesh independently reject oblique geometry with a 422 when queried).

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
        # Real bug found and fixed (2026-12-05): this check used to run unconditionally, so an
        # "adamm" job submission could be rejected over the LEGACY baseline checkpoint's
        # availability -- completely unrelated to whether AdaMM's own checkpoint is ready.
        # AdaMM's own checkpoint-availability gate is enforced asynchronously inside _run_job
        # (test_adamm_job_mode_fails_explicitly_without_a_registered_checkpoint), which this
        # leaves unchanged.
        if req.mode != "adamm" and not _checkpoint_available():
            raise HTTPException(status_code=503, detail="no baseline checkpoint acquired -- see docs/research/checkpoint_acquisition_m2b.md")

        with _jobs_lock:
            existing = (
                session.query(dbmod.InferenceJob)
                .filter(dbmod.InferenceJob.study_id == study_id, dbmod.InferenceJob.status.in_(["queued", "running"]))
                .first()
            )
            if existing is not None:
                raise HTTPException(status_code=409, detail=f"job {existing.id} already in flight for this study")
            pending_limit = pending_job_limit()
            if pending_limit is not None:
                pending = session.query(dbmod.InferenceJob).filter(dbmod.InferenceJob.status.in_(["queued", "running"])).count()
                if pending >= pending_limit:
                    raise HTTPException(
                        status_code=503,
                        detail=f"the server is busy: {pending} analyses are queued or running (limit {pending_limit}); try again shortly",
                        headers={"Retry-After": "30"},
                    )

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
        # Backend-correction directive (2026-12-05, item 2): an AdaMM row's region columns
        # are net_voxels/ed_voxels/et_voxels (disjoint NET/ED/ET), never tc_voxels/wt_voxels
        # (legacy's nested TC/WT/ET) -- those legacy columns are simply NULL on an AdaMM row
        # (see dbmod.InferenceResultRow, and _run_job's row_kwargs branch that populates one
        # set or the other based on `is_adamm`). Previously this endpoint always reported the
        # legacy key names regardless of which convention the row actually used, so an AdaMM
        # job's real result looked like {"TC": null, "WT": null, "ET": <value>} -- technically
        # present but silently wrong, exactly the kind of misleading-alias bug flagged in
        # docs/handoff/FINAL_FRONTEND_VERIFICATION.md's backend-limitations list. model_variant
        # is also surfaced explicitly so a caller never has to guess which convention applies.
        is_adamm = r.model_variant == "adamm"
        voxel_counts = {"NET": r.net_voxels, "ED": r.ed_voxels, "ET": r.et_voxels} if is_adamm else {"TC": r.tc_voxels, "WT": r.wt_voxels, "ET": r.et_voxels}
        return {
            "job_id": job.id,
            "model_variant": r.model_variant,
            "latency_seconds": r.latency_seconds,
            "peak_rss_mb": r.peak_rss_mb,
            "device": r.device,
            "missing_modalities": r.missing_modalities.split(",") if r.missing_modalities else [],
            "voxel_counts": voxel_counts,
            "mask_path": r.mask_relative_path,
            "comparison": json.loads(r.comparison_json) if r.comparison_json else None,
            # Which `variant` values the viewer/measurement/mesh/export endpoints accept for this
            # job, and the spatial-refinement provenance once a refined variant exists.
            "available_variants": (["adamm", "refined"] if r.refined_mask_relative_path else ["adamm"]) if is_adamm
            else (["improved", "baseline"] if r.baseline_mask_relative_path else ["improved"]),
            "refinement": _refinement_provenance(r),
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

def _load_job_mask(session, job_id: str, variant: str = "improved") -> tuple[np.ndarray, np.ndarray]:
    """Audit-correction (M2-C, confirmed finding #11): `variant` lets a
    comparative job's viewer endpoints address the baseline mask too,
    without rerunning baseline inference -- defaults to "improved"
    (the pre-existing behavior, unchanged for baseline/improved-mode jobs,
    backward compatible).

    "adamm" accepted as of 2026-12-05: an AdaMM job's primary mask lives at
    the same `mask_relative_path` field as an "improved"-mode job's, so
    mechanically they'd already work if a caller passed "improved" -- but
    making an AdaMM caller lie about the mode it's asking for is exactly
    the kind of leaky-abstraction gap the directive's "explicit pipeline
    selection" item flags. Accepted as a real alias, not just permitted and
    silently remapped, so `variant` in the response actually reflects what
    was asked for.

    "refined" (2026-12-06): an AdaMM job's validation-calibrated spatial
    refinement, available once POST /api/v1/jobs/{id}/refinement has
    created it. "adamm" keeps returning the unchanged AdaMM mask."""
    job = session.get(dbmod.InferenceJob, job_id)
    if job is None or job.result is None:
        if variant not in _MASK_VARIANTS:
            raise HTTPException(status_code=400, detail=_VARIANT_DETAIL)
        raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
    img = nib.load(str(_variant_mask_path(job, variant)))
    data = np.asarray(img.dataobj)  # (H, W, D, 3): NET/ED/ET for AdaMM, TC/WT/ET for legacy
    return data, img.affine


_MASK_VARIANTS = ("improved", "adamm", "baseline", "refined")
_VARIANT_DETAIL = "variant must be 'improved', 'adamm', 'baseline', or 'refined'"


def _variant_mask_path(job, variant: str) -> Path:
    """The one place a result variant is mapped to a mask file, shared by the
    viewer, measurement, mesh and export endpoints so they always agree."""
    if variant not in _MASK_VARIANTS:
        raise HTTPException(status_code=400, detail=_VARIANT_DETAIL)
    result = job.result
    if variant == "baseline":
        if not result.baseline_mask_relative_path:
            raise HTTPException(status_code=404, detail=f"job {job.id} has no persisted baseline mask (only comparative-mode jobs do)")
        return dbmod.storage_root() / result.baseline_mask_relative_path
    if variant == "refined":
        if not result.refined_mask_relative_path:
            raise HTTPException(status_code=404, detail=f"job {job.id} has no refined variant yet -- POST /api/v1/jobs/{job.id}/refinement creates it (AdaMM results only)")
        return dbmod.storage_root() / result.refined_mask_relative_path
    return dbmod.storage_root() / result.mask_relative_path


@app.get("/api/v1/jobs/{job_id}/slices/{plane}/{index}")
def get_slice(job_id: str, plane: str, index: int, region: str = "WT", variant: str = "improved") -> dict:
    if plane not in ("axial", "sagittal", "coronal"):
        raise HTTPException(status_code=400, detail="plane must be axial, sagittal, or coronal")
    if region not in REGION_CHANNEL:
        raise HTTPException(status_code=400, detail=f"region must be one of {list(REGION_CHANNEL)}")
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id, variant)
        if not is_axis_aligned(affine):
            raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
        channel = REGION_CHANNEL[region]
        vol = data[..., channel]
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[plane]
        if not (0 <= index < vol.shape[axis]):
            raise HTTPException(status_code=400, detail=f"index {index} out of range [0,{vol.shape[axis]}) for plane {plane}")
        sl = np.take(vol, index, axis=axis)
        png_bytes = _array_to_png_bytes(sl)
        return JSONResponse({"plane": plane, "index": index, "region": region, "variant": variant, "shape": list(sl.shape), "png_base64": base64.b64encode(png_bytes).decode()})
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
def get_measurements(job_id: str, variant: str = "improved") -> dict:
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id, variant)
        if not is_axis_aligned(affine):
            raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
        spacing = spacing_from_affine(affine)
        voxel_volume = spacing[0] * spacing[1] * spacing[2]
        out = {"variant": variant}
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

_mesh_locks: dict[str, threading.Lock] = {}
_mesh_locks_guard = threading.Lock()


def _mesh_lock(key: str) -> threading.Lock:
    with _mesh_locks_guard:
        return _mesh_locks.setdefault(key, threading.Lock())


@app.get("/api/v1/jobs/{job_id}/mesh/{region}")
def get_mesh(job_id: str, region: str, format: str = "glb", variant: str = "improved") -> FileResponse:
    """Manual-acceptance-testing findings (2026-12-05/06, items 3 and 6): this used to re-run
    marching cubes and overwrite the cached .glb on EVERY request. The endpoint is sync, so
    FastAPI runs concurrent requests in parallel threads; on Windows, replacing a file that a
    concurrent FileResponse has open fails (MoveFileEx, no FILE_SHARE_DELETE), and opening it
    mid-replace can fail too -- reproduced as intermittent 500s under concurrent load. Each
    (job, region, variant) mesh is now written exactly once, under a per-key lock, via a temp
    file renamed onto a path that does not exist yet; after that it is only ever read, so no
    reader can race a writer.

    The cached file's name is made from job_id and variant, so both are checked before the name
    is built (2026-12-06, before public demo use): variant against the known variants, and job_id
    against the database. A cached mesh used to be served on the name alone, so a deleted
    study's meshes stayed readable, and a variant such as "../../x" pointed outside
    storage/meshes."""
    if region not in REGION_CHANNEL:
        raise HTTPException(status_code=400, detail=f"region must be one of {list(REGION_CHANNEL)}")
    if format != "glb":
        raise HTTPException(status_code=400, detail="only glb export is implemented")
    if variant not in _MASK_VARIANTS:
        raise HTTPException(status_code=400, detail=_VARIANT_DETAIL)
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None or job.result is None:
            raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
    finally:
        session.close()
    out_path = _mesh_cache_path(job_id, region, variant)
    if not out_path.exists():
        with _mesh_lock(str(out_path)):
            if not out_path.exists():
                _write_mesh_once(job_id, region, variant, out_path)
    return FileResponse(out_path, media_type="model/gltf-binary", filename=out_path.name)


def _mesh_cache_path(job_id: str, region: str, variant: str) -> Path:
    # variant in the filename (audit-correction, M2-C, confirmed finding #11): a comparative
    # job's baseline and improved meshes for the same region must not collide on one cached path.
    return dbmod.storage_root() / "meshes" / f"{job_id}_{region}_{variant}.glb"


def _write_mesh_once(job_id: str, region: str, variant: str, out_path: Path) -> None:
    session = dbmod.get_session()
    try:
        data, affine = _load_job_mask(session, job_id, variant)
    finally:
        session.close()
    if not is_axis_aligned(affine):
        raise HTTPException(status_code=422, detail=_OBLIQUE_AFFINE_DETAIL)
    spacing = spacing_from_affine(affine)
    mask = data[..., REGION_CHANNEL[region]]
    try:
        mesh = extract_mesh(mask, spacing=spacing)
    except EmptySegmentationError:
        raise HTTPException(status_code=404, detail=f"region {region} has no segmented voxels for job {job_id} -- nothing to mesh")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_glb(mesh, tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


# --------------------------------------------------------------- RESEARCH ---

_PRIMARY_METHODOLOGY_NOTE = (
    "This endpoint's own rows/fields describe the historical MSD/SegResNet track only. Genuine "
    "AdaMM (primary methodology) evaluation results are registered as structured artifacts through "
    "POST /api/v1/research/experiments once the corrected training run's checkpoint has been "
    "evaluated -- see GET /api/v1/research/experiments and docs/handoff/ADAMM_EXECUTION_PROGRESS.md. "
    "No AdaMM evaluation numbers are fabricated here while that evaluation is pending."
)


@app.get("/api/v1/research/robustness-results")
def robustness_results() -> dict:
    json_path = RESEARCH_DIR / "robustness_baseline_results.json"
    if not json_path.exists():
        result = {"status": "not_available", "detail": "M2-B robustness experiment has not completed / produced output yet"}
    else:
        result = json.loads(json_path.read_text())
    result = dict(result)
    result["primary_methodology_note"] = _PRIMARY_METHODOLOGY_NOTE
    return _json_safe(result)


@app.get("/api/v1/research/model-provenance")
def model_provenance() -> dict:
    manifest_path = MANIFEST_DIR / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"status": "not_available"}
    manifest = dict(manifest)
    # Backend-correction directive (2026-12-05, item 5): this endpoint previously only ever
    # described the historical MSD/legacy checkpoints -- added additively here so it does not
    # disturb the existing legacy keys frontend/src/research.tsx's generic <DataView> already renders.
    manifest["historical_note"] = "The fields above describe historical/legacy checkpoints only (SegResNet, M3AE, autoPET). See primary_methodology_adamm below for the real AdaMM checkpoint provenance."
    manifest["primary_methodology_adamm"] = _primary_dataset_adamm_provenance()
    return _json_safe(manifest)


class RegisterExperimentRequest(BaseModel):
    name: str = Field(max_length=300)
    description: str | None = Field(default=None, max_length=20000)
    results_json_path: str | None = Field(default=None, max_length=500)  # relative to the project root, e.g. "artifacts/m2b/robustness_baseline_results.json"


@app.post("/api/v1/research/experiments")
def register_experiment(req: RegisterExperimentRequest) -> dict:
    session = dbmod.get_session()
    try:
        experiment = dbmod.Experiment(name=req.name, description=req.description, results_json_path=req.results_json_path)
        session.add(experiment)
        session.commit()
        return {"id": experiment.id, "name": experiment.name, "created_at": experiment.created_at.isoformat()}
    finally:
        session.close()


@app.get("/api/v1/research/experiments")
def list_experiments(limit: int = 50, offset: int = 0) -> dict:
    session = dbmod.get_session()
    try:
        total = session.query(dbmod.Experiment).count()
        rows = (
            session.query(dbmod.Experiment)
            .order_by(dbmod.Experiment.created_at.desc())
            .offset(offset).limit(limit).all()
        )
        return {
            "total": total,
            "experiments": [
                {"id": e.id, "name": e.name, "description": e.description, "results_json_path": e.results_json_path, "created_at": e.created_at.isoformat()}
                for e in rows
            ],
        }
    finally:
        session.close()


@app.get("/api/v1/research/experiments/{experiment_id}/results")
def get_experiment_results(experiment_id: str) -> dict:
    session = dbmod.get_session()
    try:
        experiment = session.get(dbmod.Experiment, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"experiment {experiment_id} not found")
        if not experiment.results_json_path:
            return {"id": experiment.id, "name": experiment.name, "status": "no results_json_path recorded for this experiment"}
        # is_relative_to, not a string prefix: "<root>_old/x.json" starts with "<root>" too.
        results_path = (PROJECT_ROOT / experiment.results_json_path).resolve()
        if not results_path.is_relative_to(PROJECT_ROOT.resolve()) or results_path.suffix != ".json" or not results_path.is_file():
            raise HTTPException(status_code=404, detail="recorded results path does not exist, is not a .json file, or is outside the project root")
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise HTTPException(status_code=422, detail=f"recorded results file is not valid JSON: {e}")
        return _json_safe({"id": experiment.id, "name": experiment.name, "results": results})
    finally:
        session.close()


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
        total_lesions = session.query(dbmod.Lesion).count()
        total_experiments = session.query(dbmod.Experiment).count()
        available_models = int(_checkpoint_available()) + int(is_improved_checkpoint_available()) + int(_adamm_student_available())
        supported_tasks = ["brain_mri_baseline_segmentation"]
        if is_improved_checkpoint_available():
            supported_tasks.append("brain_mri_improved_segmentation")
        return {
            "total_studies": total_studies,
            "completed_analyses": completed,
            "pending_analyses": pending,
            "failed_analyses": failed,
            "available_models": available_models,
            "supported_tasks": supported_tasks,
            "research_experiment_count": total_experiments,
            "total_lesions_detected": total_lesions,
            "recent_activity": [{"job_id": j.id, "status": j.status, "mode": j.mode, "created_at": j.created_at.isoformat()} for j in recent],
        }
    finally:
        session.close()


# -------------------------------------------------------------- EXPORTS -----

@app.get("/api/v1/jobs/{job_id}/export/nifti")
def export_nifti(job_id: str, variant: str | None = None) -> FileResponse:
    """`variant` as in the viewer endpoints; omitted = the job's primary mask (unchanged default)."""
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None or job.result is None:
            raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
        path = _variant_mask_path(job, variant or "improved")
        return FileResponse(path, media_type="application/gzip", filename=path.name)
    finally:
        session.close()


@app.get("/api/v1/jobs/{job_id}/export/json")
def export_json(job_id: str, variant: str | None = None) -> dict:
    """Real bug found and fixed (2026-12-05, independent audit): this used
    to call get_measurements(job_id) with no variant, so its default
    ("improved") was used for EVERY job, including AdaMM ones -- the
    exported "measurements" block reported variant="improved" for an
    AdaMM job even though "job" (get_job_result) correctly said
    model_variant="adamm" in the same response. The underlying mask file
    read is the same either way (see _load_job_mask's own docstring: an
    AdaMM job's mask lives at the same field an "improved" job's does), so
    the volumes/lesion counts were numerically correct -- only the
    self-reported variant label was wrong, silently mislabeling an AdaMM
    export as the legacy pipeline's output. Determines the real variant
    from the job's own model_variant instead of hardcoding "improved",
    preserving the previous default for every non-AdaMM (legacy) job.

    `variant` (2026-12-06) selects which mask the measurements describe, e.g.
    "refined"; the "job" block carries the refinement provenance either way."""
    result = get_job_result(job_id)
    if variant is None:
        variant = "adamm" if result.get("model_variant") == "adamm" else "improved"
    measurements = get_measurements(job_id, variant=variant)
    return {"job": result, "variant": variant, "measurements": measurements}


# ------------------------------------------------------ SPATIAL REFINEMENT ---

_REFINEMENT_NOT_CALIBRATED = (
    "spatial refinement is not calibrated: configs/spatial_refinement_selected.json is written by "
    "scripts/run_spatial_refinement_evaluation.py validate"
)


def _refinement_provenance(result_row) -> dict | None:
    return json.loads(result_row.refinement_json) if result_row is not None and result_row.refinement_json else None


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.post("/api/v1/jobs/{job_id}/refinement")
def create_refinement(job_id: str) -> dict:
    """Optional analysis on a completed AdaMM job: validation-calibrated
    spatial refinement (oncoscope.postprocessing.spatial_refinement) with the
    configuration frozen by the validation phase. Writes a second mask next to
    the original and records its provenance; the original mask and everything
    derived from it stay available unchanged as variant "adamm". Idempotent:
    a job is refined once, and later calls return the stored provenance."""
    with _mesh_lock(f"refinement:{job_id}"):
        session = dbmod.get_session()
        try:
            job = session.get(dbmod.InferenceJob, job_id)
            if job is None or job.result is None or job.status != "completed":
                raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
            row = job.result
            if row.model_variant != "adamm":
                raise HTTPException(status_code=400, detail="spatial refinement applies to AdaMM results (NET/ED/ET) only")
            existing = _refinement_provenance(row)
            if existing and row.refined_mask_relative_path and (dbmod.storage_root() / row.refined_mask_relative_path).exists():
                return {"job_id": job_id, "variant": "refined", "created": False, **existing}
            try:
                config, record = load_selected_refinement_config()
            except FileNotFoundError:
                raise HTTPException(status_code=503, detail=_REFINEMENT_NOT_CALIBRATED)

            source_path = dbmod.storage_root() / row.mask_relative_path
            image = nib.load(str(source_path))
            masks = np.asarray(image.dataobj, dtype=np.uint8).transpose(3, 0, 1, 2)
            # Only the modalities this job's inference actually used: a file uploaded to the
            # study after the job ran is listed in the job's missing_modalities and stays out.
            missing = set(row.missing_modalities.split(",")) if row.missing_modalities else set()
            inputs = {
                f.modality: dbmod.storage_root() / f.relative_path
                for f in job.study.files if f.modality in ADAMM_REQUIRED_MODALITIES and f.modality not in missing
            }
            if not inputs:
                raise HTTPException(status_code=409, detail="no input MRI is stored for this study, so the anatomical foreground cannot be computed")
            arrays = [np.asarray(nib.load(str(path)).dataobj) for path in inputs.values()]
            started = time.perf_counter()
            try:
                foreground = anatomical_foreground(arrays)
                refined, report = refine_segmentation(masks, foreground, float(abs(np.linalg.det(image.affine[:3, :3]))), config)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"spatial refinement cannot run on this result: {exc}")
            seconds = time.perf_counter() - started

            out_path = study_dir(job.study_id) / f"job_{job.id}_refined_mask.nii.gz"
            # The temporary name is shorter than the final one: Windows without long-path
            # support rejects paths over 260 characters, and a name built from the final
            # name plus a UUID failed under a deep storage root although the final file
            # fit. nibabel picks the format from the ".nii.gz" ending.
            tmp_path = out_path.with_name(f".{uuid.uuid4().hex}.tmp.nii.gz")
            try:
                nib.save(nib.Nifti1Image(refined.transpose(1, 2, 3, 0), image.affine), str(tmp_path))
                os.replace(tmp_path, out_path)
            finally:
                tmp_path.unlink(missing_ok=True)

            removed = report.removed_components
            provenance = {
                "method": "validation-calibrated spatial refinement (oncoscope.postprocessing.spatial_refinement)",
                "config": config.to_dict(),
                "protocol_canonical_sha256": record.get("protocol_canonical_sha256"),
                "selection_frozen_at": record.get("frozen_at"),
                "test_verdict": (record.get("test_verdict") or {}).get("verdict"),
                "source_variant": "adamm",
                "source_mask": row.mask_relative_path,
                "source_mask_sha256": _sha256_file(source_path),
                "refined_mask": str(out_path.relative_to(dbmod.storage_root())),
                "refined_mask_sha256": _sha256_file(out_path),
                "foreground_modalities": sorted(inputs),
                "voxels_before": report.voxels_before,
                "voxels_after": report.voxels_after,
                "removed_outside_foreground_voxels": report.removed_outside_foreground_voxels,
                "components_considered": report.n_components_considered,
                "components_removed": len(removed),
                "removed_component_volume_mm3": float(sum(c["volume_mm3"] for c in removed)),
                "latency_seconds": seconds,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            row.refined_mask_relative_path = provenance["refined_mask"]
            row.refinement_json = json.dumps(provenance)
            session.commit()
            return {"job_id": job_id, "variant": "refined", "created": True, **provenance}
        finally:
            session.close()


@app.get("/api/v1/jobs/{job_id}/refinement")
def get_refinement(job_id: str) -> dict:
    session = dbmod.get_session()
    try:
        job = session.get(dbmod.InferenceJob, job_id)
        if job is None or job.result is None:
            raise HTTPException(status_code=404, detail=f"no completed result for job {job_id}")
        provenance = _refinement_provenance(job.result)
        if provenance is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} has no refined variant yet -- POST /api/v1/jobs/{job_id}/refinement creates it")
        return {"job_id": job_id, "variant": "refined", **provenance}
    finally:
        session.close()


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
