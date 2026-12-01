# M2-B Session Verification Report

CPU-first backend completion cycle. Scope and authorization: see the user's
"ONCOSCOPE 3D — CPU-FIRST BACKEND COMPLETION" directive (2026-12-01).
Status labels used throughout: **VERIFIED / PARTIAL / BLOCKED / IMPLEMENTED
BUT UNTESTED / NOT STARTED**.

## 1. Actual checkpoint inventory

| Checkpoint | Status | Evidence |
|---|---|---|
| MONAI `brats_mri_segmentation` (plain SegResNet) | **VERIFIED acquired, loadable** | `data/checkpoints/monai_brats_mri_segmentation/model.pt`, SHA-256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`, Apache-2.0. Strict `load_state_dict`: 0 missing, 0 unexpected keys -- `tests/test_checkpoint_compat.py` (2/2 passing) |
| M3AE | **BLOCKED** | repo (`github.com/ccarliu/m3ae`) ships training code only, confirmed via GitHub API content listing -- no `.pt`/`.pth` release artifact exists to download |
| autoPET baseline | **BLOCKED** | same finding, `github.com/lab-midas/autoPET` |
| SegResNetVAE (faithful Myronenko 2018) | **IMPLEMENTED, UNTRAINED** | carried over from M2-A, no checkpoint exists or is claimed |

Full detail: [`docs/research/checkpoint_acquisition_m2b.md`](../research/checkpoint_acquisition_m2b.md).

## 2. Real inference evidence

**VERIFIED.** `oncoscope/inference/predict.py::run_inference()` executed for
real: a standalone manual run on val-patient BRATS_004 (61.9s, device=cpu,
peak RSS ~1GB), the automated test suite (`tests/test_inference_pipeline.py`,
4/4 passing, including a deliberately-missing-modality case), the Task-3
robustness experiment (12 real inferences), and the Task-8 live e2e HTTP
workflow (1 more real inference via an actually-running server). All
results come from the real acquired checkpoint on real MSD NIfTI files --
no random-weight or synthetic-mask output was ever presented as a result.

## 3. CPU inference performance

**VERIFIED, measured, not estimated.**

| Metric | Value | Source |
|---|---|---|
| Single-patient latency (standalone) | 61.9s | manual run, BRATS_004 |
| Single-patient latency (under experiment loop, OS cache warm) | 37-50s, mean ~43s | `artifacts/m2b/robustness_baseline_results.csv`, 12 rows |
| Single-patient latency (via live HTTP API) | 29.8s | `artifacts/m2b/e2e_workflow_results.json` |
| Peak RSS | ~1000-1050 MB | measured via `psutil`, both standalone and API runs |
| Device | cpu (no CUDA available in this environment) | `torch.cuda.is_available()` == False, confirmed in `oncoscope/api/main.py::device_info` and every `InferenceResult.device` |

Latency varies with OS file-cache warmth and system load (confirmed by the
spread above) -- reported as a real range, not a single cherry-picked number.

## 4. Baseline failure findings

**VERIFIED.** See [`07_EXPERIMENTAL_RESULTS.md`](07_EXPERIMENTAL_RESULTS.md)
in full. Headline: missing FLAIR is the most severe and most patient-
dependent failure mode measured (WT Dice drop of 28-58 points depending on
patient); simulated bias field had negligible effect (genuine negative
result, reported honestly).

## 5. Implemented improvements

**NOT STARTED as an active "improvement," by deliberate, evidence-based
decision** -- see §9 of `07_EXPERIMENTAL_RESULTS.md` for the reasoning: the
measured dominant failure mode (missing-modality) needs a *learned*
remediation, which requires training, out of scope for this training-free
cycle. No training-free candidate (connected-component filtering,
confidence refinement) was applied as a claimed fix without evidence it
addresses what was actually measured. The *measurement* primitives
(`oncoscope/evaluation/tumor_analytics.py`) are VERIFIED and ready for a
future cycle that does have training budget.

## 6. Actual comparative results

**PARTIAL.** Baseline-vs-corruption comparisons: VERIFIED (§4 above).
Baseline-vs-*improved*-model comparisons: **NOT STARTED** -- there is no
trained improved model to compare against (§5, §7). `mode=comparative`
job submissions are accepted by the API but always fail with an explicit
`error_detail` rather than fabricating a comparison.

## 7. Feature-distillation implementation and execution status

**IMPLEMENTED BUT UNTESTED (training result); VERIFIED (code/gradient
correctness).** `oncoscope/models/improved/distillation.py` -- teacher
(frozen)/student feature-extraction via forward hooks on the SegResNet
bottleneck, MSE feature-alignment loss, combined with segmentation loss.
4/4 tests passing (`tests/test_distillation.py`): teacher frozen/student
trainable, matching feature shapes, gradients reach every student
parameter through both loss terms, and the distillation term measurably
changes gradients vs. segmentation-loss-alone (rules out an accidental
`.detach()`). No real training run was executed -- not authorized this
training-free cycle.

## 8. Full backend endpoint inventory

**VERIFIED.** 26 OpenAPI paths, real exported schema:
[`openapi.json`](openapi.json). Full table with status per endpoint:
[`02_API_CONTRACT.md`](02_API_CONTRACT.md).

## 9. Database and storage status

**VERIFIED.** SQLite via SQLAlchemy (`oncoscope/storage/db.py`).
Persistence-across-restart verified two ways: (a)
`tests/test_api_v1.py::test_db_persistence_across_fresh_connections`
(fresh Session object, same file); (b) for real, via the live e2e test --
the server was killed and restarted between the first (crashed) and second
e2e attempt, and `GET /api/v1/dashboard` on the new process correctly
showed `total_studies: 2` including the study created against the *first*
(killed) server process. Restart-recovery for orphaned jobs (both
`running` and `queued` orphans) VERIFIED by
`tests/test_api_v1.py::test_restart_recovery_marks_orphaned_running_jobs_failed`
and `..._queued_jobs_failed`, and **also by a real occurrence**: the
second e2e run's dashboard still showed the first run's crashed job
correctly recoverable (see §15 commit `8f604d1` for the fix that made this
possible, found via this session's own process-restart incident).

## 10. End-to-end workflow results

**VERIFIED**, against an actually-running `uvicorn` server (not
TestClient): create study → upload 4 real BRATS_006 modality files →
validate → submit baseline job → poll → completed → result (29.8s
latency) → axial slice (real PNG, base64-encoded) → tumor measurements
(WT: 141,882 mm³, 1 lesion) → GLB mesh (200 OK, 748,740 bytes, real
marching-cubes geometry) → NIfTI export (168,008 bytes) → JSON export →
dashboard (real counts) → 3 negative paths (404 nonexistent study, 400
out-of-range slice, 503 whole-body). Full output:
`artifacts/m2b/e2e_workflow_results.json`, `e2e_export_mask.nii.gz`,
`e2e_export_result.json`. **This run found and fixed 2 real bugs** (a
crashing `NameError` on every job submission, and a related orphaned-job
recovery gap) that 90 passing unit/API tests had not caught -- see commit
`258f79e`.

## 11. Regression and integration test results

**VERIFIED.** `94 passed` (`.venv/Scripts/python.exe -m pytest tests/ -q`),
up from 54 at M1 close. Breakdown of what's new this cycle: checkpoint
compatibility (2), real inference pipeline (4), versioned API + security
negative-paths + DB persistence + restart recovery (20), mesh/tumor-
analytics (6), whole-body adapter (2), distillation gradient-correctness
(4). One test was found flaky under full-suite CPU contention (a 1-second
poll window was too tight for background-thread scheduling under load,
not a product bug) and fixed to poll up to 10s; reran the full suite
afterward to confirm `94 passed` with no flakes.

## 12. Whole-body PET/CT status

**BLOCKED**, disclosed, scope retained architecturally.
`oncoscope/inference/whole_body_adapter.py` defines the real call contract;
`POST /api/v1/whole-body/jobs` returns 503 with the specific reason (no
autoPET data/checkpoint acquired this session). 2/2 adapter tests passing.

## 13. Frontend integration documentation

**VERIFIED.** [`02_API_CONTRACT.md`](02_API_CONTRACT.md),
[`03_FRONTEND_INTEGRATION.md`](03_FRONTEND_INTEGRATION.md),
[`openapi.json`](openapi.json) (real, exported from the running app, not
hand-written).

## 14. Startup commands (Windows)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

Tests: `.venv\Scripts\python.exe -m pytest tests/ -q`. Full detail
including env vars: [`08_DEPLOYMENT_AND_REPRODUCIBILITY.md`](08_DEPLOYMENT_AND_REPRODUCIBILITY.md).

## 15. Git commit and remote status

Branch `master`, HEAD `258f79e2cd63ed3e26dad9b045736490ae2a0a08` at report
time. This session's commits (oldest first): `25671bf` (Task 1), `46e0a86`
(Task 2), `e682c6f` (Task 4), `b65796d` (Tasks 5-6), `8766b40` (Task 7),
`8f604d1` (self-audit fixes), `58aa5c1` (Task 3), `258f79e` (Task 8 + bug
fixes). **Not pushed** -- no remote push was requested or authorized.

## 16. Remaining blockers

See [`06_REMAINING_BLOCKERS.md`](06_REMAINING_BLOCKERS.md) for the full
list with reasons. Summary: GPU training (external, needs Colab),
autoPET data acquisition (external, manual TCIA steps documented),
BraTS2018/MSD patient-overlap resolution (no public crosswalk found).
None of these blocked any task that was independently completable this
cycle.

## 17. Final requirements traceability matrix

See [`00_REQUIREMENTS_TRACEABILITY.md`](00_REQUIREMENTS_TRACEABILITY.md).

---

## Direct answers to the directive's required questions

- **Can the backend start successfully?** Yes -- VERIFIED, started for
  real multiple times this session via `uvicorn`.
- **Can real medical scans be uploaded?** Yes -- VERIFIED, 4 real BRATS_006
  NIfTI files uploaded via live HTTP multipart POST in the e2e run.
- **Can verified trained models segment those scans?** Yes -- VERIFIED,
  using the acquired pretrained reference checkpoint (overlap-uncertain,
  disclosed).
- **Are tumor measurements genuine?** Yes -- VERIFIED, computed from the
  real predicted mask via `scipy.ndimage.label`, not fabricated.
- **Are segmentation overlays spatially correct?** VERIFIED for geometry
  preservation (same affine in/out, this dataset is already isotropic
  RAS so no resampling mismatch was exercised); slice-plane-to-array-axis
  mapping tested indirectly via the e2e run's successful axial slice
  retrieval, not independently unit-tested against a known oblique-affine
  case (**PARTIAL** on that specific sub-claim -- disclosed, not hidden).
- **Can actual tumor geometry be reconstructed?** Yes -- VERIFIED, real
  marching-cubes GLB export from the real predicted mask.
- **Are baseline and improved modes operational?** Baseline: VERIFIED.
  Improved/comparative: **PARTIAL** -- accepted by the API contract,
  correctly fail with an explicit reason (no trained improved checkpoint
  exists).
- **Are research results scientifically defensible?** Yes, with the
  disclosed overlap-uncertainty caveat and the honestly-reported negative
  result (bias field) -- VERIFIED as *defensible*, not as *definitive*.
- **Are all assigned requirements satisfied?** No -- whole-body PET/CT and
  real feature-distillation training are **BLOCKED**/deferred, by
  external dependency and explicit training-free scope respectively, both
  disclosed in `06_REMAINING_BLOCKERS.md`.
- **Are tests passing?** Yes -- 94/94, VERIFIED.
- **Can a frontend developer integrate directly using the provided API
  contract?** Yes for the implemented endpoints (VERIFIED, real OpenAPI
  JSON) -- with the explicit caveat that `improved`/`comparative`/
  whole-body paths return structured unavailability, not a working
  feature, which `03_FRONTEND_INTEGRATION.md` calls out by name.
- **Is frontend development genuinely the only remaining engineering
  stage?** No. GPU-dependent backend work (real distillation training,
  faithful VAE training) and autoPET data acquisition remain, both
  explicitly external/deferred and documented, not silently dropped.
