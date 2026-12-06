# API Contract (M2-B)

Real OpenAPI JSON exported from the running app: [`openapi.json`](openapi.json)
(30 endpoint paths, generated via `app.openapi()` -- never hand-written, so it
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
| Inference | `POST /api/v1/studies/{id}/jobs` | `{"mode": "baseline"\|"improved"\|"comparative"}`; 409 if a job is already queued/running for this study; 503 if no checkpoint acquired; `improved`/`comparative` fail with an explicit `error_detail` until a checkpoint is imported (`scripts/import_gpu_results.py`), then work automatically |
| | `GET /api/v1/jobs/{id}` | status/progress/error_detail |
| | `GET /api/v1/jobs/{id}/result` | 409 if not yet completed; includes `comparison` (non-null only for completed `comparative`-mode jobs) |
| | `POST /api/v1/jobs/{id}/cancel` | only while `queued` (see Known Limitations) |
| Viewer | `GET /api/v1/jobs/{id}/slices/{plane}/{index}?region=` | `plane` in `{axial,sagittal,coronal}`, `region` in `{TC,WT,ET}`; returns base64 PNG; 400 on out-of-range index; 422 if the study's affine is oblique |
| Analytics | `GET /api/v1/jobs/{id}/measurements` | per-region volume, lesion count, per-lesion centroid/bbox/physical dims; 422 if the study's affine is oblique |
| 3D | `GET /api/v1/jobs/{id}/mesh/{region}?format=glb` | binary GLB file response; 404 if the region has no foreground voxels; 422 if the study's affine is oblique |
| Research | `GET /api/v1/research/robustness-results` | serves the real Task-3 JSON once it exists |
| | `GET /api/v1/research/model-provenance` | serves `data/manifests/checkpoint_manifest.json`, plus the imported-improved-checkpoint's metadata once one exists |
| | `POST /api/v1/research/experiments` | `{"name": str, "description"?: str, "results_json_path"?: str}` -- registers an experiment pointing at a results file already on disk |
| | `GET /api/v1/research/experiments?limit=&offset=` | paginated list |
| | `GET /api/v1/research/experiments/{id}/results` | reads and returns the registered `results_json_path`'s contents; 404 if the path is missing or escapes the project root |
| Dashboard | `GET /api/v1/dashboard` | real DB-derived counts, no hardcoded numbers; now includes `research_experiment_count`, `total_lesions_detected` |
| Exports | `GET /api/v1/jobs/{id}/export/nifti?variant=` | binary file response; `variant` optional (default: the job's primary mask) |
| | `GET /api/v1/jobs/{id}/export/json?variant=` | combined result + measurements for the requested variant; top-level `variant` names it |
| Refinement | `POST /api/v1/jobs/{id}/refinement` | AdaMM jobs only: creates the validation-calibrated `refined` variant next to the unchanged `adamm` mask; idempotent; 400 legacy job, 404 not completed, 409 no stored inputs, 422 invalid inputs, 503 not calibrated. See `CODEX_SPATIAL_REFINEMENT_API.md` |
| | `GET /api/v1/jobs/{id}/refinement` | provenance of the refined variant; 404 if none |
| Whole-body | `POST /api/v1/whole-body/jobs` | always 503 this session -- see Task 7 |

Every result endpoint (slices, measurements, mesh, exports) takes `variant` in `{improved, adamm, baseline, refined}`; `GET /jobs/{id}/result` lists the job's `available_variants` and its `refinement` provenance.

## Medical coordinate conventions

- Masks are stored and returned in the **original scan's affine/geometry** -- `run_inference()`
  never resamples the output away from the input's native voxel grid (MSD Task01 is
  already isotropic 1mm RAS in this dataset, so no inverse-resample was needed in practice;
  the geometry-preservation code path is real, not a no-op coincidence -- see
  `oncoscope/inference/predict.py::save_segmentation_nifti` which writes using `result.affine`
  taken directly from the loaded input file).
- `plane` axis mapping: `axial`→array axis 2, `coronal`→axis 1, `sagittal`→axis 0 -- valid only
  because this dataset's affine is axis-aligned RAS; `get_slice`/`get_measurements`/`get_mesh`
  all check this explicitly (`oncoscope.evaluation.tumor_analytics.is_axis_aligned`) and return
  422 rather than silently mapping planes/spacing wrong on a genuinely oblique/rotated affine.
- Mesh vertices and per-axis physical spacing are both derived via
  `oncoscope.evaluation.tumor_analytics.spacing_from_affine` -- the norm of each affine column,
  not just its diagonal entry (the two coincide for an axis-aligned affine, which is this
  dataset's real case, but only the column-norm is correct in general; a diagonal-only read
  was an actual bug found and fixed in M2-C, see `docs/handoff/06_REMAINING_BLOCKERS.md` item 11).

## Known limitations (disclosed, not hidden)

- `cancel` only works for `queued` jobs. A `running` job executes
  `run_inference()` synchronously inside its background thread; MONAI's
  `SlidingWindowInferer` has no callback/cancellation hook to attach a
  cooperative check to, so stopping it mid-inference would need a
  hand-rolled inference loop or a separate killable process -- out of
  scope for either cycle so far, for this specific, confirmed reason.
- `comparative` mode persists the improved model's mask (same row shape as
  `improved` mode) plus a `comparison_json` summary (baseline-vs-improved
  voxel counts/latency) -- not two full persisted masks. A client wanting
  the baseline mask too submits a separate `mode=baseline` job.
