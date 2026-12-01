# Frontend Integration Guide (M2-B)

No frontend code was written (out of scope). This maps each planned frontend
module to the real backend endpoints it would call.

| Frontend module | Backend endpoints |
|---|---|
| Dashboard | `GET /api/v1/dashboard` |
| Study management | `POST/GET/DELETE /api/v1/studies`, `POST /api/v1/studies/{id}/upload`, `POST /api/v1/studies/{id}/validate` |
| New analysis | `POST /api/v1/studies/{id}/jobs`, poll `GET /api/v1/jobs/{id}` |
| Brain MRI workstation | `GET /api/v1/jobs/{id}/slices/{plane}/{index}`, `GET /api/v1/jobs/{id}/measurements` |
| Whole-body PET/CT workstation | `POST /api/v1/whole-body/jobs` -- **will 503 until data/checkpoint acquired; build the "unavailable" state, not a happy path, until this changes** |
| 3D tumor viewer | `GET /api/v1/jobs/{id}/mesh/{region}` (GLB; load with any glTF loader, e.g. three.js `GLTFLoader`) |
| Baseline vs improved comparison | `GET /api/v1/research/robustness-results` once Task 3 data exists; `mode=comparative` jobs currently always fail (no improved model) |
| Robustness laboratory | same `robustness-results` endpoint -- contains per-condition Dice/IoU/HD95/precision/recall/FP/FN |
| Research analytics | `GET /api/v1/research/model-provenance`, `GET /api/v1/research/robustness-results` |
| Experiment history | `experiments` DB table exists; no endpoint populates/lists it yet (NOT STARTED) |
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
