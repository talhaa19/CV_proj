# Frontend Integration Guide (M2-B / M2-C)

No frontend code was written (out of scope). This maps each planned frontend
module to the real backend endpoints it would call.

| Frontend module | Backend endpoints |
|---|---|
| Dashboard | `GET /api/v1/dashboard` -- now includes `research_experiment_count` and `total_lesions_detected`, both real DB-derived counts |
| Study management | `POST/GET/DELETE /api/v1/studies`, `POST /api/v1/studies/{id}/upload`, `POST /api/v1/studies/{id}/validate` |
| New analysis | `POST /api/v1/studies/{id}/jobs` (`mode`: `baseline` always available once a checkpoint is acquired; `improved`/`comparative` become available automatically once `scripts/import_gpu_results.py` has registered a trained checkpoint -- check `GET /api/v1/system/capabilities` first), poll `GET /api/v1/jobs/{id}` |
| Brain MRI workstation | `GET /api/v1/jobs/{id}/slices/{plane}/{index}`, `GET /api/v1/jobs/{id}/measurements` -- both now return **422** with an explicit reason if the study's affine is oblique/rotated (this project's own data is axis-aligned, so this is a defensive path, not the expected case) |
| Whole-body PET/CT workstation | `POST /api/v1/whole-body/jobs` -- **will 503 until data/checkpoint acquired; build the "unavailable" state, not a happy path, until this changes** |
| 3D tumor viewer | `GET /api/v1/jobs/{id}/mesh/{region}` (GLB; load with any glTF loader, e.g. three.js `GLTFLoader`) -- same 422-on-oblique-affine caveat as the workstation endpoints |
| Baseline vs improved comparison | `mode=comparative` job's `GET /api/v1/jobs/{id}/result` now includes a `comparison` field (baseline vs. improved voxel counts + latency) once an improved checkpoint is imported; until then it fails with an explicit `error_detail`, not a fabricated comparison |
| Robustness laboratory | `GET /api/v1/research/robustness-results` -- real M2-B measured data (missing-FLAIR/noise/bias-field/resolution conditions), per-condition Dice/IoU/HD95/precision/recall/FP/FN |
| Research analytics | `GET /api/v1/research/model-provenance`, `GET /api/v1/research/robustness-results`, `GET /api/v1/research/experiments`, `GET /api/v1/research/experiments/{id}/results` |
| Experiment history | `POST /api/v1/research/experiments` (register), `GET /api/v1/research/experiments` (list, paginated) -- now implemented; a results-producing script (e.g. the Task-3 robustness run) calls the POST once with its output file's path, the frontend lists/reads from there |
| Export center | `GET /api/v1/jobs/{id}/export/{nifti,json}` |
| System settings | `GET /api/v1/system/capabilities`, `GET /api/v1/system/device` |

## Job polling workflow

```
POST /api/v1/studies/{id}/jobs {"mode": "baseline"}  -> {job_id, status: "queued"}
GET  /api/v1/jobs/{job_id}                           -> {status: "running", progress: 0.1}
... poll every ~2s ...
GET  /api/v1/jobs/{job_id}                           -> {status: "completed", progress: 1.0}
GET  /api/v1/jobs/{job_id}/result                     -> voxel counts, latency, device
```

A single real baseline job on this CPU-only machine took ~60-90s wall-clock
for one patient (see `docs/handoff/05_VERIFICATION_REPORT.md`) -- the
frontend should poll on an interval (2-5s), not expect sub-second completion.

## Upload workflow

`multipart/form-data` POST with a single `file` field and a `modality` query
param. Either upload one `.nii.gz` per MRI modality (`FLAIR`/`T1w`/`T1gd`/`T2w`)
or a single 4-channel volume with `modality=4D`. Call `validate` after all
uploads to get an explicit `missing_modalities` list before submitting a job.

## Data refresh behavior

No websocket/SSE push exists -- the frontend must poll `GET /api/v1/jobs/{id}`
and `GET /api/v1/dashboard`. Not implemented this session (NOT STARTED); noted
as a reasonable future improvement, not attempted here given time budget.

## TypeScript types

Not hand-generated this session -- the real `docs/handoff/openapi.json` is
sufficient to generate them with a standard tool (e.g. `openapi-typescript
docs/handoff/openapi.json`), which a frontend developer can run themselves;
generating and committing the `.ts` output here would drift from the schema
the moment any endpoint changes, so the OpenAPI JSON is the source of truth.
