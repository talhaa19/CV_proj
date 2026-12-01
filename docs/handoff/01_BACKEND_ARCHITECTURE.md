# Backend Architecture (M2-B, CPU-first cycle)

## Layout

```
oncoscope/
  api/main.py              FastAPI app, versioned /api/v1/ routes
  inference/predict.py     real sliding-window inference pipeline (CPU/auto-CUDA)
  inference/whole_body_adapter.py   PET/CT seam -- unavailable, no data acquired
  models/baseline/segresnet_reference.py   plain SegResNet (pretrained checkpoint target)
  models/baseline/segresnet_vae_faithful.py  Myronenko VAE reproduction (untrained)
  models/improved/distillation.py   teacher/student feature-distillation scaffold
  evaluation/metrics.py, tumor_analytics.py   Dice/HD95/IoU, volumes, connected components
  visualization/mesh.py    marching-cubes + dependency-free GLB writer
  storage/db.py            SQLAlchemy models (SQLite)
  storage/files.py         path-traversal-safe, size-limited upload handling
  preprocessing/transforms.py   channel reordering, label conversion, MONAI transform wrappers
```

## Request flow (baseline inference)

1. `POST /api/v1/studies` creates a `Study` row.
2. `POST /api/v1/studies/{id}/upload?modality=...` validates filename/size, writes to
   `data/app_storage/studies/{id}/`, records a `StudyFile` row with SHA-256.
3. `POST /api/v1/studies/{id}/validate` checks all 4 MRI modalities (or a single "4D" file)
   are present; sets `Study.status`.
4. `POST /api/v1/studies/{id}/jobs` (mode=baseline) creates an `InferenceJob` row and
   runs `oncoscope.inference.predict.run_inference()` on a background thread -- loads
   the real acquired checkpoint (cached in `CheckpointRegistry`), reorders channels,
   runs `MONAI SlidingWindowInferer`, writes a real `(H,W,D,3)` NIfTI mask to
   `data/app_storage/studies/{id}/job_{job_id}_mask.nii.gz`, and an `InferenceResultRow`.
5. `GET /api/v1/jobs/{id}` / `.../result` poll status/progress/result.
6. `.../slices/{plane}/{index}`, `.../measurements`, `.../mesh/{region}`, `.../export/*`
   all read the same mask file back off disk -- no result is held only in memory.

`mode=improved` and `mode=comparative` jobs are accepted (not rejected at submission)
but fail immediately with an explicit `error_detail` -- no trained improved checkpoint
exists this session. This keeps the contract stable for the frontend (submit/poll a
job the same way regardless of mode) without faking a result.

## Database

SQLite via SQLAlchemy, default path `data/app_storage/oncoscope.db` (override with
`ONCOSCOPE_DB_PATH`). Tables: `studies`, `study_files`, `inference_jobs`,
`inference_results`, `lesions` (schema defined, not yet populated by the API --
measurements are computed on-demand from the mask file rather than cached; a future
iteration could persist them via this table), `experiments`, `activity_events`.
Large binary volumes live on the filesystem (`data/app_storage/studies/`,
`.../meshes/`), never as DB blobs. `ONCOSCOPE_STORAGE_ROOT` overrides the storage
root -- used by tests to isolate from the real runtime data.

Concurrency: one in-flight job per study, enforced with a lock + a DB query inside
that lock before creating a new job row (409 if one is already queued/running).

## Security measures implemented

- `oncoscope/storage/files.py::safe_filename` rejects any filename containing a path
  separator or `..`, and only `.nii`/`.nii.gz` suffixes -- tested in `tests/test_api_v1.py`.
- Upload size capped at `MAX_UPLOAD_BYTES` (500MB), returns 413 if exceeded.
- Study/job IDs are UUIDs; non-existent IDs return 404, not a stack trace.
- Slice/mesh endpoints validate `plane`/`region`/`index` against explicit allow-lists
  and real array bounds before touching the array.

## Startup (Windows)

```powershell
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

Environment variables: `ONCOSCOPE_DB_PATH`, `ONCOSCOPE_STORAGE_ROOT` (both optional,
default under `data/app_storage/`).
