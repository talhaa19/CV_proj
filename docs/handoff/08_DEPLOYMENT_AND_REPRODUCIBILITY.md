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
