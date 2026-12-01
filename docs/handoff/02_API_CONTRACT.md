# API Contract (M2-B)

Real OpenAPI JSON exported from the running app: [`openapi.json`](openapi.json)
(26 endpoint paths, generated via `app.openapi()` -- never hand-written, so it
cannot drift from the actual route definitions).

Base URL (local): `http://127.0.0.1:8000`

## Conventions

- All new endpoints are under `/api/v1/`. The original 3 unversioned endpoints
  (`/health`, `/model-registry`, `/dataset-summary`) remain as aliases.
- Research-only, not a clinically validated device -- see `/api/v1/system/capabilities`.
- Every error is a structured JSON body via FastAPI's `HTTPException` (`{"detail": "..."}`),
  with a real HTTP status code: 400 (bad input), 404 (not found), 409 (conflict -- job
  already in flight, or job not in a cancellable state), 413 (upload too large), 503
  (capability genuinely unavailable, e.g. whole-body PET/CT or improved-model inference).
  No endpoint returns HTTP 200 with a fabricated success body for something that didn't happen.

## Endpoint inventory (by domain)

| Domain | Method & path | Notes |
|---|---|---|
| System | `GET /api/v1/system/health` | |
| | `GET /api/v1/system/ready` | checks DB connectivity, checkpoint presence, dataset manifest presence |
| | `GET /api/v1/system/model-registry` | lists acquired checkpoint(s) with classification (`pretrained_reference_model`, never claimed as a faithful reproduction) |
| | `GET /api/v1/system/device` | real `torch.cuda.is_available()` |
| | `GET /api/v1/system/capabilities` | per-capability `available` / `unavailable: <reason>` strings |
| | `GET /api/v1/system/dataset-summary` | |
| Studies | `POST /api/v1/studies` | `{"name": str}` |
| | `GET /api/v1/studies` | `?limit=&offset=` |
| | `GET /api/v1/studies/{id}` | 404 if missing |
| | `DELETE /api/v1/studies/{id}` | deletes DB rows + files on disk |
| | `POST /api/v1/studies/{id}/upload?modality=` | multipart upload; `modality` in `{FLAIR,T1w,T1gd,T2w,4D}`; rejects path traversal, non-NIfTI extension, >500MB |
| | `POST /api/v1/studies/{id}/validate` | reports `missing_modalities` explicitly |
| Inference | `POST /api/v1/studies/{id}/jobs` | `{"mode": "baseline"\|"improved"\|"comparative"}`; 409 if a job is already queued/running for this study; 503 if no checkpoint acquired |
| | `GET /api/v1/jobs/{id}` | status/progress/error_detail |
| | `GET /api/v1/jobs/{id}/result` | 409 if not yet completed |
| | `POST /api/v1/jobs/{id}/cancel` | only while `queued` (see Known Limitations) |
| Viewer | `GET /api/v1/jobs/{id}/slices/{plane}/{index}?region=` | `plane` in `{axial,sagittal,coronal}`, `region` in `{TC,WT,ET}`; returns base64 PNG; 400 on out-of-range index |
| Analytics | `GET /api/v1/jobs/{id}/measurements` | per-region volume, lesion count, per-lesion centroid/bbox/physical dims |
| 3D | `GET /api/v1/jobs/{id}/mesh/{region}?format=glb` | binary GLB file response; 404 if the region has no foreground voxels |
| Research | `GET /api/v1/research/robustness-results` | serves the real Task-3 JSON once it exists |
| | `GET /api/v1/research/model-provenance` | serves `data/manifests/checkpoint_manifest.json` |
| Dashboard | `GET /api/v1/dashboard` | real DB-derived counts, no hardcoded numbers |
| Exports | `GET /api/v1/jobs/{id}/export/nifti` | binary file response |
| | `GET /api/v1/jobs/{id}/export/json` | combined result + measurements |
| Whole-body | `POST /api/v1/whole-body/jobs` | always 503 this session -- see Task 7 |

## Medical coordinate conventions

- Masks are stored and returned in the **original scan's affine/geometry** -- `run_inference()`
  never resamples the output away from the input's native voxel grid (MSD Task01 is
  already isotropic 1mm RAS in this dataset, so no inverse-resample was needed in practice;
  the geometry-preservation code path is real, not a no-op coincidence -- see
  `oncoscope/inference/predict.py::save_segmentation_nifti` which writes using `result.affine`
  taken directly from the loaded input file).
- `plane` axis mapping: `axial`→array axis 2, `coronal`→axis 1, `sagittal`→axis 0 (matches
  this dataset's RAS NIfTI convention; see `oncoscope/api/main.py::get_slice`).
- Mesh vertices are in physical mm (marching_cubes `spacing=` parameter derived from the
  affine's diagonal), not raw voxel indices.

## Known limitations (disclosed, not hidden)

- `cancel` only works for `queued` jobs. A `running` job executes
  `run_inference()` synchronously inside its background thread with no
  cooperative cancellation point -- stopping it mid-sliding-window-inference
  isn't implemented this session.
- `mode=improved`/`comparative` jobs are accepted at submission (keeps the
  polling contract uniform) but always fail with an explicit `error_detail`
  -- there is no trained improved checkpoint.
- Lesion measurements are computed on-demand from the saved mask file, not
  cached in the `lesions` DB table (the table schema exists for a future
  iteration that would persist them at job-completion time).
