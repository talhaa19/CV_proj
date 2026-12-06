# Requirements Traceability Matrix (M2-B / M2-C)

Maps the assigned project scope (CLAUDE.md) and both CPU-first directives'
tasks to what was actually implemented/verified. Status labels: VERIFIED /
PARTIAL / IMPLEMENTED BUT UNTESTED / BLOCKED / NOT STARTED.

| Requirement | Status | Evidence |
|---|---|---|
| Multimodal brain MRI tumor segmentation | VERIFIED (pretrained reference model) | `oncoscope/inference/predict.py`, real inference on BRATS_004/006, `tests/test_inference_pipeline.py` |
| Whole-body PET/CT segmentation | BLOCKED (no data/checkpoint) | `oncoscope/inference/whole_body_adapter.py`; reason documented in `docs/research/autopet_acquisition_plan.md` |
| Missing-modality robustness | PARTIAL (measured + full training pipeline ready, not yet GPU-executed) | Task 3 results (`artifacts/m2b/robustness_baseline_results.{csv,json}`); M2-C training code (`oncoscope/models/improved/{distillation,training,augmentation}.py`), the three-arm Colab notebook (`notebooks/OncoScope3D_Final_GPU_Training.ipynb`) |
| Artifact reduction (noise, bias field, resolution) | PARTIAL (measured; Gaussian-noise augmentation implemented in the M2-C training pipeline, not yet GPU-executed) | Task 3 results; `oncoscope/models/improved/augmentation.py::gaussian_noise_augmentation` |
| Feature distillation | IMPLEMENTED BUT UNTESTED (result), VERIFIED (gradient correctness + training-loop correctness) | `tests/test_distillation.py` (4/4), `tests/test_distillation_training.py` (7/7, both arms, checkpoint resume); no real training run executed -- requires the Colab GPU cycle |
| False-positive reduction | VERIFIED (implemented and evaluated, 2026-12-06); selected filter NOT SUPPORTED (protocol v1); foreground masking alone SUPPORTED, small effect (protocol v2) | validation-calibrated spatial refinement for AdaMM (`oncoscope/postprocessing/spatial_refinement.py`), protocol pre-registered in `configs/spatial_refinement_protocol.json` (commit `ed64a96`). Test, 13 patients × complete/missing-T1Gd: false-positive volume −1.95 mL per case and class-mean Dice +0.002, but detected lesions fell from 56 to 45 of 178, so not supported. Protocol v2 (`configs/spatial_refinement_protocol_v2.json`, commit `698efbe`), the other 26 test patients × the same two conditions, foreground masking alone: false-positive volume −0.75 mL per case (95% CI −1.08 to −0.51), class-mean Dice +0.0007 (0.0004 to 0.0010), no lesion lost (100 of 326 matched in both), so supported. `docs/research/spatial_refinement_contribution.md`, `artifacts/spatial_refinement/RESULTS.md`, `artifacts/spatial_refinement/confirmatory_v2/RESULTS.md`; optional `refined` variant in the API (still v1's configuration) |
| Pixel/voxel-level accuracy reporting | VERIFIED | Dice/IoU/HD95/precision/recall/FP-FN-volume (M2-B); lesion-level precision/recall + paired bootstrap CI added M2-C (`oncoscope/evaluation/metrics.py`, `tests/test_gpu_results_pipeline.py`) |
| Patient-level, frozen, hashed splits | VERIFIED (carried over from M1, not re-touched) | `data/manifests/msd_task01_splits.json`, hash unchanged; M2-C's GPU-package train subset verified as a subset of `train` only, never touching val/test (`scripts/build_final_gpu_package.py::verify_no_leakage`) |
| No fabricated metrics/checkpoints | VERIFIED by construction | every number in `artifacts/m2b/` traces to a real inference call; see `docs/handoff/05_VERIFICATION_REPORT.md` |
| Full backend API | VERIFIED (baseline-mode endpoints; improved/comparative now functional once a checkpoint is imported, verified with a fake-but-structurally-valid checkpoint), PARTIAL (whole-body) | `docs/handoff/02_API_CONTRACT.md`, `docs/handoff/openapi.json` (30 paths), `tests/test_model_registry.py` |
| Database persistence | VERIFIED, including an additive schema migration on the real pre-existing dev database | `tests/test_api_v1.py::test_db_persistence_across_fresh_connections`, `::test_add_missing_columns_migrates_an_old_schema_db_without_losing_rows` |
| Lesion/experiment persistence | VERIFIED (M2-C -- was the known M2-B gap) | `tests/test_api_v1.py::test_lesions_are_persisted_after_a_completed_job`, `::test_register_and_list_experiments` |
| Geometry correctness (spacing, oblique-affine handling) | VERIFIED, including a real bug fix | `oncoscope/evaluation/tumor_analytics.py::spacing_from_affine`/`is_axis_aligned`; `tests/test_mesh_and_analytics.py` -- see `docs/handoff/06_REMAINING_BLOCKERS.md` item 11 |
| 3D mesh generation | VERIFIED | `tests/test_mesh_and_analytics.py`, real GLB files under `data/app_storage/meshes/` when exercised via the API |
| End-to-end HTTP workflow | see `docs/handoff/05_VERIFICATION_REPORT.md` for the M2-B session's actual run | |
| GPU execution package (2-3GB subset, Colab notebook, instructions) | VERIFIED (package build + notebook CPU-verification), BLOCKED (actual GPU execution -- requires the user to run it) | `scripts/build_final_gpu_package.py`, `notebooks/OncoScope3D_Final_GPU_Training.ipynb`; see `docs/handoff/SESSION_REPORT_m2c_gpu_package.md` for the actual built-zip evidence (hash, size, patient counts) |
| Frontend integration contract | VERIFIED (contract produced); frontend itself intentionally NOT STARTED (out of scope) | `docs/handoff/02_API_CONTRACT.md`, `03_FRONTEND_INTEGRATION.md`, `openapi.json` |

See `docs/handoff/05_VERIFICATION_REPORT.md` (M2-B) and
`docs/handoff/SESSION_REPORT_m2c_gpu_package.md` (M2-C) for the full
session reports with exact evidence pointers, and `06_REMAINING_BLOCKERS.md`
for what is genuinely still open.
