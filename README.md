# OncoScope 3D

Group G-18 (assigned topic: Tumor Detection). Multimodal brain MRI + whole-body PET/CT tumor detection and segmentation — missing-modality robustness, artifact reduction, feature distillation, false-positive reduction. Frontend is out of scope.

## Status

See [`docs/milestones/`](docs/milestones/) for gate reports. Currently: M2-C
closed -- on top of M2-B's backend (real pretrained checkpoint, real CPU
inference, versioned FastAPI + SQLite, 3D mesh export, measured baseline
robustness results, live e2e HTTP test), this cycle added: a self-contained
2.656GB GPU execution package + a fully-wired three-arm (baseline/control-
student/distilled-student) Colab training notebook, a model-import
mechanism so `improved`/`comparative` inference modes switch on
automatically once a trained checkpoint lands, lesion/experiment DB
persistence, and a real spacing/oblique-affine bug fix. GPU training itself
(real feature-distillation training) is still deferred -- it requires you
to actually run the notebook on a Colab GPU; see
[`docs/handoff/06_REMAINING_BLOCKERS.md`](docs/handoff/06_REMAINING_BLOCKERS.md)
and [`docs/handoff/OncoScope3D_GPU_Instructions.txt`](docs/handoff/OncoScope3D_GPU_Instructions.txt).
Full session reports:
[`docs/handoff/05_VERIFICATION_REPORT.md`](docs/handoff/05_VERIFICATION_REPORT.md) (M2-B),
[`docs/handoff/SESSION_REPORT_m2c_gpu_package.md`](docs/handoff/SESSION_REPORT_m2c_gpu_package.md) (M2-C).

### Running the backend

```powershell
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

See [`docs/handoff/02_API_CONTRACT.md`](docs/handoff/02_API_CONTRACT.md) for the endpoint inventory and [`docs/handoff/openapi.json`](docs/handoff/openapi.json) for the real exported schema.

## Research references

See [`docs/research/00_registry.md`](docs/research/00_registry.md).

## Environment

- Local: CPU-only (no GPU on this machine). Used for development, validation, and tests — not training.
- Training: Google Colab GPU. See `notebooks/colab_setup.ipynb`.
- Project venv: Python 3.12 (`.venv`), pinned in `requirements.txt` for Colab compatibility.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Layout

```
oncoscope/            # package: data_acquisition, validation, preprocessing,
                       # models/{baseline,improved}, training, evaluation,
                       # inference, api, experiment_tracking
data/
  raw/                 # gitignored — immutable once acquired
  processed/           # gitignored — derived cache
  manifests/           # tracked — hashes, splits, provenance
docs/
  research/            # paper summaries and the reference registry
  milestones/          # gate reports (M0, M1, ...)
tests/
scripts/
notebooks/
configs/
```

## Data provenance

Raw data is never committed. Every acquired file is SHA-256-hashed and recorded in `data/manifests/`, which is the source of truth for what was downloaded, from where, and under what license — see `docs/research/00_registry.md` and the milestone reports for exact sources.
