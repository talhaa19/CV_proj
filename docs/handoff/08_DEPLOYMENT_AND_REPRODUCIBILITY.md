# Deployment and Reproducibility (M2-B)

## Environment

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` now also pins `psutil`, `SQLAlchemy`, `scikit-image`,
`python-multipart` (added this session, all free/open-source, all pinned to
the exact installed version via `pip freeze`).

## Acquiring the checkpoint (not committed to git -- `*.pt` is gitignored)

```powershell
$base = "https://huggingface.co/MONAI/brats_mri_segmentation/resolve/main"
New-Item -ItemType Directory -Force data/checkpoints/monai_brats_mri_segmentation
Invoke-WebRequest "$base/models/model.pt" -OutFile data/checkpoints/monai_brats_mri_segmentation/model.pt
```

Verify against the recorded hash in `data/manifests/checkpoint_manifest.json`
(`860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`) before trusting it.

## Running the backend

```powershell
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

For the primary AdaMM methodology's own checkpoint acquisition/provenance
(a different checkpoint from the legacy one above, at
`data/checkpoints/adamm_deployment/`), see
`ADAMM_EXECUTION_PROGRESS.md` and `GET /api/v1/system/dataset-summary`'s
`primary_dataset_pretreat_metstobrain_masks.checkpoint_provenance` for the
currently-deployed checkpoint's own verified sha256/readiness state.

## Running tests

```powershell
.venv\Scripts\python.exe -m pytest tests/ -q
```

## Reproducing the M2-B robustness experiment

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe scripts\run_m2b_robustness_experiments.py
```

Deterministic given the same checkpoint and val-split patients (Gaussian
noise uses a fixed seed, `np.random.default_rng(42)`). Writes incrementally
to `artifacts/m2b/robustness_baseline_results.{csv,json}` so an interruption
doesn't lose completed rows (see the module docstring in the script for why
this matters -- an earlier run in this session lost ~16 real inferences to
exactly this problem before the incremental-write fix).

## What's reproducible vs environment-dependent

- Checkpoint hash, dataset split hash, state_dict compatibility: fully
  reproducible on any machine.
- Exact latency/memory numbers: CPU-speed-dependent, reported as this
  session's measurements, not universal constants.
- GPU-dependent work (faithful VAE training, real distillation training):
  requires Colab, not reproducible locally -- see `06_REMAINING_BLOCKERS.md`.

## Configuration (manual acceptance testing, 2026-12-05, item 7)

Everything below is an environment variable read at process start; none is
required for local/dev use (every default reproduces this session's
behavior exactly, and every test in `tests/` runs with none of them set).

| Variable | Default | Purpose |
|---|---|---|
| `ONCOSCOPE_DB_PATH` | `data/app_storage/oncoscope.db` (see `oncoscope/storage/db.py`) | SQLite DB location |
| `ONCOSCOPE_STORAGE_ROOT` | `data/app_storage/` | uploaded files, masks, meshes |
| `ONCOSCOPE_MAX_UPLOAD_BYTES` | `524288000` (500MB) | per-file upload cap, enforced during streaming (not after fully buffering) |
| `ONCOSCOPE_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:3000,http://127.0.0.1:3000,https://cv-proj-flame.vercel.app` | comma-separated exact browser origins allowed to call this API; when set it replaces the defaults; a trailing `/` is dropped and `*` is refused at startup |
| `ONCOSCOPE_API_KEY` | unset (no auth) | if set, every request except `/health`, `/api/v1/system/health`, `/docs`, `/openapi.json`, `/redoc` must send a matching `X-API-Key` header |

Example for a non-localhost deployment:

```powershell
$env:ONCOSCOPE_API_KEY = "<a real random secret>"
$env:ONCOSCOPE_CORS_ORIGINS = "https://your-frontend.example.com"
$env:ONCOSCOPE_STORAGE_ROOT = "D:\oncoscope-data"
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 0.0.0.0 --port 8000
```

### Access controls

This app ships with **no authentication by default** -- correct for
same-machine localhost use (every manual test this project has run), wrong
for anything reachable over a network. Before exposing this backend beyond
localhost:

- Set `ONCOSCOPE_API_KEY` (see table above). This is a single shared
  secret, not per-user auth -- adequate for a demo/review deployment behind
  a reverse proxy, not for a multi-tenant production service.
- Set `ONCOSCOPE_CORS_ORIGINS` to the exact frontend origin(s); never `*`
  once `allow_credentials=True` is in effect (browsers already refuse this
  combination, but don't rely on the browser catching a misconfiguration).
- CORS wraps the whole application, outside the API-key check and the JSON
  500 handler (`_OncoScopeAPI` in `oncoscope/api/main.py`). Browser
  preflights (OPTIONS with `Access-Control-Request-Method`) are answered
  without a key; every actual request still needs `X-API-Key`, and allowed
  origins receive CORS headers on 401, 404 and 500 responses too. Allowed
  methods: GET, POST, DELETE, OPTIONS. Allowed request headers: `X-API-Key`,
  `Content-Type`. Exposed response headers: `Content-Disposition`,
  `X-File-Sha256`. Until 2026-12-06 the key check ran first and answered
  every preflight with a bare 401, which blocked the Vercel frontend.
- Terminate TLS in front of this process (nginx/Caddy/a cloud load
  balancer) -- it only speaks plain HTTP itself.
- There is no per-IP rate limiting or request throttling. A reverse proxy
  or API gateway should add this before public exposure; otherwise a
  single caller can exhaust CPU (see "Resource constraints" below) or disk
  (via repeated large uploads).

### Upload limits

`ONCOSCOPE_MAX_UPLOAD_BYTES` (default 500MB/file) is enforced while
streaming the request body in bounded 1MB chunks (`_read_upload_bounded`
in `oncoscope/api/main.py`), so an oversized upload is rejected (413)
before it is ever fully buffered into memory -- not just checked
afterward. There is currently no cap on the total number of files per
study, the total storage consumed across all studies, or concurrent
in-flight uploads; a deployment exposed to untrusted callers should add
one of those (e.g. a reverse-proxy-level per-client quota, or a periodic
job pruning old studies) rather than relying on the per-file limit alone.

### Storage persistence

- SQLite DB (`ONCOSCOPE_DB_PATH`) and uploaded files/masks/meshes
  (`ONCOSCOPE_STORAGE_ROOT`) are both plain filesystem paths -- back them
  up like any other stateful data (a filesystem snapshot or periodic copy;
  there is no built-in backup/export endpoint).
- SQLite itself does not tolerate concurrent writers well across multiple
  *processes* (a single `uvicorn` process with its own thread pool, as run
  here, is fine -- SQLAlchemy serializes writes within one process). Do
  not run multiple backend processes against the same `ONCOSCOPE_DB_PATH`
  without switching to a server-based DB (e.g. Postgres) first.
- Deleting a study (`DELETE /api/v1/studies/{id}`) removes its row and its
  on-disk files; there is no soft-delete/undo.
- Schema changes are additive and applied at startup
  (`oncoscope/storage/db.py::_add_missing_columns`). The first start of a
  backend that includes spatial refinement (December 6, 2026) adds two
  nullable columns to `inference_results` (`refined_mask_relative_path`,
  `refinement_json`); existing rows and masks are not touched. The refined
  variant is available once `configs/spatial_refinement_selected.json` is
  present (it is tracked in git); see `CODEX_SPATIAL_REFINEMENT_API.md`.
- Path length: on Windows without long-path support, every path must stay
  under 260 characters. The longest name the backend itself creates is a
  refined mask, `studies/<study id>/job_<job id>_refined_mask.nii.gz`,
  106 characters past `ONCOSCOPE_STORAGE_ROOT`, so keep the root under
  150 characters. The default root (`D:\Projects\TZ_CV_Proj\data\app_storage`,
  39 characters) is well inside that. Uploaded files keep their own names,
  which add to this.

### Resource constraints

- Inference (both the legacy SegResNet pipeline and AdaMM) runs on CPU by
  default and is single-request-at-a-time-per-job but NOT globally
  queued/rate-limited: nothing currently stops N studies' inference jobs
  from all running concurrently in separate threads, each consuming a full
  CPU core and substantial RAM for the duration of a sliding-window
  inference pass (tens of seconds to low minutes per job on this session's
  hardware -- see `artifacts/adamm_cpu/*.json` for measured latencies).
  Under concurrent load this can exhaust CPU/RAM well before any single
  request fails outright. A production deployment should add a bounded
  job queue (e.g. a fixed-size worker pool) rather than relying on thread
  creation being naturally self-limiting.
- Mesh generation (`GET /api/v1/jobs/{id}/mesh/{region}`) and measurements
  (`GET /api/v1/jobs/{id}/measurements`) are synchronous, CPU-bound
  (marching cubes / connected-components) and run in FastAPI's default
  thread pool; completed-job mesh results are cached on disk after the
  first request (`storage_root()/meshes/`) so repeat views are cheap, but
  the very first request for a given (job, region, variant) still pays
  the full computation cost inline.
- No GPU is used or required; see `06_REMAINING_BLOCKERS.md` for the
  separate GPU-dependent training work, which is unrelated to serving.
