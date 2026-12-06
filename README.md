# OncoScope 3D

Group G-18, assigned topic: Tumor Detection.

OncoScope 3D segments brain metastases on multimodal MRI (T1, T1Gd, T2,
FLAIR) when some sequences are missing. It re-implements the AdaMM
teacher-student method from the paper's equations, trains it within a CPU
budget on the Pretreat-MetsToBrain-Masks dataset, serves it through a
FastAPI backend and shows the results in a React workstation with 2D
overlays and 3D meshes. The group's own addition on top of the AdaMM
baseline is a training-free, validation-calibrated false-positive filter.

Research prototype only: not a medical device and not clinically
validated.

## Status at submission (December 6, 2026)

| Part | State | Evidence |
|---|---|---|
| AdaMM architecture (GARM, BBDM, LGRM) | re-implemented from the paper, unit-tested | [`docs/research/adamm_traceability.md`](docs/research/adamm_traceability.md), `tests/test_adamm_*.py` |
| Training | reduced CPU protocol (64³ patches; teacher 11 epochs, student 16 epochs), not the paper's GPU schedule | [`docs/handoff/ADAMM_TRAINING_AUDIT.md`](docs/handoff/ADAMM_TRAINING_AUDIT.md) |
| Evaluation | 8 validation patients × 15 modality combinations = 120 observations | [`artifacts/adamm_cpu/final_experiment_artifact.json`](artifacts/adamm_cpu/final_experiment_artifact.json), [`docs/handoff/FINAL_SUBMISSION_VERIFICATION.md`](docs/handoff/FINAL_SUBMISSION_VERIFICATION.md) |
| Spatial refinement (own contribution) | two pre-registered tests on held-out test patients: the selected filter not supported (detected lesions lost); foreground masking alone supported, with a small effect | [`docs/research/spatial_refinement_contribution.md`](docs/research/spatial_refinement_contribution.md) |
| Backend | FastAPI, SQLite, optional API key, CORS allowlist | [`docs/handoff/02_API_CONTRACT.md`](docs/handoff/02_API_CONTRACT.md), [`docs/handoff/openapi.json`](docs/handoff/openapi.json) |
| Frontend | React, Vite, NiiVue, Three.js (built by Codex; the last two frontend commits by Claude Code); Vercel demo | [`frontend/README.md`](frontend/README.md) |
| Whole-body PET/CT | not done: no data or checkpoint was acquired | [`docs/research/whole_body_pet_ct_status_m2c.md`](docs/research/whole_body_pet_ct_status_m2c.md) |

Measured AdaMM accuracy is low, as expected from the reduced budget.
Complete-input mean Dice on the 8 validation patients, teacher / student:
NET 0.008 / 0.000, ED 0.364 / 0.269, ET 0.232 / 0.212. The student fails on
necrosis and produces many false-positive edema fragments. Sections 10 and
12 of `docs/handoff/10_ADAMM_SUBMISSION_REPORT.md` were written before the
evaluation and still say PENDING; the results are in the two evidence files
in the Evaluation row above.

### Own contribution: spatial refinement

The configuration chosen on the validation patients removes predictions
outside the brain, core components under 50 mm³ and edema-only components
under 250 mm³. It was then tested once on 13 test patients no earlier step
had used, with and without T1Gd (26 paired cases). Whole-tumor
false-positive volume fell in every case (−1.95 mL per case, 95% CI −2.39
to −1.60) and class-mean Dice rose by 0.002, but the number of detected
lesions fell from 56 to 45 of 178. The verdict rule, fixed before testing,
treats any lost lesion as a failure, so the improvement is **not
supported**.

A second protocol, committed before it ran, then tested foreground masking
alone on the 26 test patients not yet used (52 paired cases). No lesion was
lost (100 of 326 matched with and without it), false-positive volume fell
by 0.75 mL per case (95% CI 0.51 to 1.08) and class-mean Dice rose by
0.0007 (0.0004 to 0.0010): **supported**, but small, about 2% of the
false-positive volume, because most false positives lie inside the brain.
The API offers the refined output as an optional `refined` variant next to
the unchanged AdaMM output. That variant still applies the first
protocol's configuration; switching it to foreground masking alone is a
decision for the group. Method, tables and figures:
[`docs/research/spatial_refinement_contribution.md`](docs/research/spatial_refinement_contribution.md).

## Running locally

Backend (Python 3.12 virtual environment, see below):

```powershell
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

| Variable | Effect |
|---|---|
| `ONCOSCOPE_API_KEY` | when set, every request needs a matching `X-API-Key` header except CORS preflights, the two health endpoints and the API docs (`/docs`, `/openapi.json`, `/redoc`); unset means no authentication (local use only) |
| `ONCOSCOPE_CORS_ORIGINS` | comma-separated exact origins; default: local Vite dev and preview ports plus `https://cv-proj-flame.vercel.app` |
| `ONCOSCOPE_DB_PATH`, `ONCOSCOPE_STORAGE_ROOT` | database file and upload/mask storage; default under `data/app_storage/` |
| `ONCOSCOPE_FRONTEND_DIST` | serve a built frontend (`frontend/dist`, built with `VITE_API_BASE` unset) from the same origin as the API; unset means API only |

Limits for anonymous public use (request rate, body size, inference queue,
total storage, volume size) are off by default; see
[`docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md`](docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md).

The AdaMM checkpoints are expected under `data/checkpoints/adamm_deployment/`
(not in git; the delivery ZIP carries them under `deployment/`). Frontend: see
[`frontend/README.md`](frontend/README.md) (`npm ci`, then `.\start.ps1` or
`npm run dev`, http://127.0.0.1:5173).

### Portable offline demo

For a Windows laptop without internet, Vercel or a tunnel. Build the bundle
on this machine (the only step that downloads anything):

```powershell
.venv\Scripts\python.exe scripts\build_portable_demo.py --build-wheelhouse --zip
```

It writes `portable_build\OncoScope3D_Portable_Demo.zip` (not in git). On
the laptop: extract it to a short path, run `SETUP.bat` once, then
`START_DEMO.bat`, which opens http://127.0.0.1:8765/; `STOP_DEMO.bat` stops
it. Details: [`docs/deployment/PORTABLE_DEMO.md`](docs/deployment/PORTABLE_DEMO.md).
Optional stable public link through Tailscale Funnel:
[`docs/deployment/TAILSCALE_FUNNEL.md`](docs/deployment/TAILSCALE_FUNNEL.md).

### Tests

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

Last full run (December 6, 2026, CPU): 352 passed, 13 skipped, none
failed, in 3 min 34 s. Twelve of the skipped tests need the legacy MSD
Task01 raw data, which is not on this machine; one needs a CUDA GPU.

## Reproducing the research

1. Dataset: manual download described in
   [`docs/handoff/ADAMM_DATASET_ACQUISITION.md`](docs/handoff/ADAMM_DATASET_ACQUISITION.md),
   then `scripts/run_adamm_dataset_validation.py` (integrity checks and the
   frozen, hashed patient-level split: 137 train, 24 validation, 39 test).
2. Training and evaluation: the commands and their history are in
   [`docs/handoff/ADAMM_EXECUTION_PROGRESS.md`](docs/handoff/ADAMM_EXECUTION_PROGRESS.md);
   evaluation is `scripts/run_adamm_evaluation.py`.
3. Spatial refinement: `scripts/run_spatial_refinement_evaluation.py` with
   the phases `validate`, `test`, `figures`, `report`, in that order, under
   [`configs/spatial_refinement_protocol.json`](configs/spatial_refinement_protocol.json);
   then `confirm` under
   [`configs/spatial_refinement_protocol_v2.json`](configs/spatial_refinement_protocol_v2.json).
   Both have run. `validate` will not overwrite the frozen selection
   without `--force`, and `confirm` refuses to run a second time.

Environment: CPU only (no local GPU). `py -3.12 -m venv .venv`, then
`.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Repository layout

```
oncoscope/          Python package
  models/adamm/     AdaMM teacher, student, GARM, BBDM, LGRM
  inference/        sliding-window CPU inference (AdaMM and legacy models)
  postprocessing/   spatial refinement (own contribution)
  evaluation/       voxel and lesion metrics, tumor analytics
  api/, storage/    FastAPI app and SQLAlchemy persistence
frontend/           React workstation (Codex)
scripts/            dataset validation, training, evaluation, delivery
configs/            refinement protocol and frozen selection
artifacts/          results: adamm_cpu/, spatial_refinement/; m1, m2a, m2b
                    and overnight_cpu hold earlier-milestone results
docs/               handoff/ (API, deployment, reports), research/, milestones/
data/               raw/ and processed/ gitignored; manifests/ tracked
tests/
```

## Documentation

- API: [`docs/handoff/02_API_CONTRACT.md`](docs/handoff/02_API_CONTRACT.md)
- Deployment and access control: [`docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md`](docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md)
- Final frontend verification: [`docs/handoff/FINAL_SUBMISSION_VERIFICATION.md`](docs/handoff/FINAL_SUBMISSION_VERIFICATION.md)
- Training audit and known defects: [`docs/handoff/ADAMM_TRAINING_AUDIT.md`](docs/handoff/ADAMM_TRAINING_AUDIT.md)
- Requirements traceability: [`docs/handoff/00_REQUIREMENTS_TRACEABILITY.md`](docs/handoff/00_REQUIREMENTS_TRACEABILITY.md)
- Open items: [`docs/handoff/06_REMAINING_BLOCKERS.md`](docs/handoff/06_REMAINING_BLOCKERS.md)
- References: [`docs/research/00_registry.md`](docs/research/00_registry.md)

The earlier MSD Task01 / SegResNet work (milestones M1 to M2-C) is kept as
history. It is not evidence for AdaMM.

## Sources and licences

- Method: Zhu et al., "No Modality Left Behind: Adapting to Missing
  Modalities via Knowledge Distillation for Brain Tumor Segmentation",
  *Medical Image Analysis* 112, 104108 (2026),
  [doi:10.1016/j.media.2026.104108](https://doi.org/10.1016/j.media.2026.104108).
  The authors' repository has no licence, so no code was copied; the model
  was written from the paper.
- Data: Ramakrishnan et al., Pretreat-MetsToBrain-Masks, *Scientific Data*
  11 (2024), TCIA [doi:10.7937/6be1-r748](https://doi.org/10.7937/6be1-r748),
  CC BY 4.0. Raw data, processed data and weights are never committed;
  hashes and provenance are in `data/manifests/`.

## AI assistance

The code and documents were written with AI coding agents directed by the
group: Claude Code (backend, research tooling, evaluation, documentation,
late frontend fixes) and Codex (frontend). Results come from the scripts and artifacts listed
above, not from the agents' text. The group is responsible for reviewing
and explaining them.
