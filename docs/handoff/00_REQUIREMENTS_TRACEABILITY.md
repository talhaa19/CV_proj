# Requirements Traceability Matrix (M2-B)

Maps the assigned project scope (CLAUDE.md) and the CPU-first directive's
10 tasks to what was actually implemented/verified this session. Status
labels: VERIFIED / PARTIAL / IMPLEMENTED BUT UNTESTED / BLOCKED / NOT STARTED.

| Requirement | Status | Evidence |
|---|---|---|
| Multimodal brain MRI tumor segmentation | VERIFIED (pretrained reference model) | `oncoscope/inference/predict.py`, real inference on BRATS_004/006, `tests/test_inference_pipeline.py` |
| Whole-body PET/CT segmentation | BLOCKED (no data/checkpoint) | `oncoscope/inference/whole_body_adapter.py`; reason documented in `docs/research/autopet_acquisition_plan.md` |
| Missing-modality robustness | PARTIAL (measured + distillation scaffold) | Task 3 results (`artifacts/m2b/robustness_baseline_results.{csv,json}`), distillation code (`oncoscope/models/improved/distillation.py`) |
| Artifact reduction (noise, bias field, resolution) | PARTIAL (measured, no remediation implemented yet) | Task 3 results; see `docs/handoff/07_EXPERIMENTAL_RESULTS.md` for whether any training-free remediation was justified by the measured evidence |
| Feature distillation | IMPLEMENTED BUT UNTESTED (result), VERIFIED (gradient correctness) | `tests/test_distillation.py` 4/4 passing; no real training run executed (not authorized this cycle -- training-free improvements only) |
| False-positive reduction | PARTIAL / see 07 | connected-component analytics implemented (`oncoscope/evaluation/tumor_analytics.py`); whether FP-filtering was warranted depends on Task 3's measured FP volumes |
| Pixel/voxel-level accuracy reporting | VERIFIED | Dice/IoU/HD95/precision/recall/FP-FN-volume all computed in Task 3, reusing M1's `oncoscope/evaluation/metrics.py` |
| Patient-level, frozen, hashed splits | VERIFIED (carried over from M1, not re-touched) | `data/manifests/msd_task01_splits.json`, hash unchanged |
| No fabricated metrics/checkpoints | VERIFIED by construction | every number in `artifacts/m2b/` traces to a real inference call; see `docs/handoff/05_VERIFICATION_REPORT.md` |
| Full backend API | VERIFIED (baseline-mode endpoints), PARTIAL (improved/comparative, whole-body) | `docs/handoff/02_API_CONTRACT.md`, `docs/handoff/openapi.json` |
| Database persistence | VERIFIED | `tests/test_api_v1.py::test_db_persistence_across_fresh_connections` |
| 3D mesh generation | VERIFIED | `tests/test_mesh_and_analytics.py`, real GLB files under `data/app_storage/meshes/` when exercised via the API |
| End-to-end HTTP workflow | see `docs/handoff/05_VERIFICATION_REPORT.md` for this session's actual run | |
| Frontend integration contract | VERIFIED (contract produced); frontend itself intentionally NOT STARTED (out of scope) | `docs/handoff/02_API_CONTRACT.md`, `03_FRONTEND_INTEGRATION.md`, `openapi.json` |

See `docs/handoff/05_VERIFICATION_REPORT.md` for the full 17-point session
report with exact evidence pointers, and `06_REMAINING_BLOCKERS.md` for what
is genuinely still open.
