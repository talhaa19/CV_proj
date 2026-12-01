# Milestone Tracker

| Milestone | Scope | Status | Report |
|---|---|---|---|
| M0 | Environment inspection, research/source verification, acquisition planning | Complete | (delivered in-session 2026-11-27, not yet saved as a file — ask if you want it added here) |
| M1 | Real data acquisition (budget-capped), integrity validation, splits, backend skeleton, Colab prep | **VERIFIED complete** (2026-11-27) | `docs/milestones/M1_gate_report.md` (to be added if requested) |
| M2-A | GPU pilot prep: faithful-baseline audit, CPU QA, Colab execution package, compute-feasibility benchmark design, autoPET prep | Prep complete, GPU execution itself still pending (external, needs the user to run Colab) | `docs/milestones/M2A_GPU_PILOT.md` |
| M2-B | CPU-first backend completion: pretrained checkpoint acquisition, real CPU inference, bounded robustness experiments, distillation scaffold, full FastAPI backend + DB + mesh + exports, live e2e test | **Closed** (2026-12-01) | `docs/handoff/05_VERIFICATION_REPORT.md` |
| M2-C | GPU execution package (2-3GB subset + three-arm distillation notebook + instructions), remaining CPU backend items (lesion/experiment persistence, improved-mode switch-on-import, oblique-affine fix), self-contained Colab handoff | **Closed, GPU execution itself still pending** (2026-12-01) | `docs/handoff/SESSION_REPORT_m2c_gpu_package.md` |

## M2-B closure evidence (VERIFIED, not claimed)

- Acquired MONAI `brats_mri_segmentation` pretrained SegResNet checkpoint (Apache-2.0, SHA-256
  `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`), strict state_dict load
  (zero missing/unexpected keys). M3AE and autoPET confirmed BLOCKED -- no downloadable
  checkpoint exists in either repo. See `docs/research/checkpoint_acquisition_m2b.md`.
- Real CPU sliding-window inference implemented and run on val-split patients (never test).
  Overlap-uncertain with the checkpoint's own training data -- disclosed, not hidden.
- 12 real-inference robustness experiment (2 val patients x 6 conditions): missing-FLAIR is
  the most severe, most patient-dependent measured failure (WT Dice drops 28-58 points);
  simulated bias field had negligible effect (genuine negative result). See
  `docs/handoff/07_EXPERIMENTAL_RESULTS.md`.
- Teacher/student feature-distillation scaffold implemented, gradient-correctness-verified
  (4/4 tests) -- no training run executed (training-free cycle by explicit scope).
- Versioned FastAPI backend (`/api/v1/`), SQLite persistence (restart-recovery verified for
  both 'running' and 'queued' orphaned jobs), real marching-cubes mesh export (GLB), real
  tumor measurements, NIfTI/JSON export. Live end-to-end HTTP workflow against an actually
  running server passed, after finding and fixing 2 real bugs no unit test had caught.
- Whole-body PET/CT: architectural seam only, explicitly marked unavailable (503) -- no
  data/checkpoint acquired, consistent with the deferred-to-M2 decision already on record.
- 94/94 tests passing (up from 54 at M1 close). True session-cumulative real-inference
  wall-clock: ~40 minutes of the approved 60-minute budget.
- Full requirements traceability, API contract, and remaining-blockers documentation in
  `docs/handoff/`.

## M2-C closure evidence (VERIFIED, not claimed)

- Built and fully verified `OncoScope3D_Final_GPU_Package.zip`: 2,655,922,122
  bytes (2.656GB), SHA-256 `c6ab8c206865bfc8b3541d74f3916de7bfd149a3a3c6c1ed809dff17c91dfce4`.
  All 72 val + 73 test patients (full, unmodified frozen split), plus 123/339
  train patients (seeded, stratified by the split's own tumor-volume
  tertiles, never by measured performance). Verified by zip-integrity test,
  extraction into a clean temp directory outside the repo, re-hashing the
  checkpoint from the extracted copy (matched), and hashing 8 randomly
  sampled patients across all three splits against the subset manifest
  (8/8 matched).
- `notebooks/OncoScope3D_Final_GPU_Training.ipynb`: 41 cells, valid
  nbformat, every CPU-checkable import confirmed to resolve (`pyflakes`).
  Two real bugs found and fixed before any GPU time could be spent on
  them: a missing `run_distillation_training` import, and a materially
  more important one -- the training-time pipeline was missing the
  MSD-to-checkpoint channel reordering (fixed at the source in
  `oncoscope/preprocessing/transforms.py`, with a regression test against
  real patient data, not papered over in notebook code).
- `oncoscope/inference/model_registry.py` + `scripts/import_gpu_results.py`:
  improved/comparative inference modes verified to switch on automatically
  once a checkpoint is imported -- tested end-to-end (before-import
  failure -> after-import success on the identical request) with a
  fake-but-structurally-valid checkpoint, never a real trained one.
- Real bug found and fixed while wiring the GPU notebook's evaluation step:
  `get_measurements`/`get_mesh` computed voxel spacing from only the
  affine's diagonal, silently wrong for a rotated affine. Fixed
  (column-norm) with all three geometry endpoints now explicitly
  rejecting (422) genuinely oblique geometry.
- Lesion/experiment DB persistence implemented (previously known gaps);
  an additive schema migration verified against the session's own real
  pre-existing dev database (1 row preserved, column added live).
- 125/125 tests passing (up from 94 at M2-B close).
- Whole-body PET/CT: rechecked via live web search (not just GitHub code
  search); still BLOCKED, one new unverified checkpoint lead recorded for
  a future session (`docs/research/whole_body_pet_ct_status_m2c.md`).
- Full report: `docs/handoff/SESSION_REPORT_m2c_gpu_package.md`.

## M1 closure evidence (VERIFIED, not claimed)

- 484/484 labeled patients (imagesTr + labelsTr) processed by `scripts/run_m1_data_pipeline.py`. 266 unlabeled imagesTs entries never touched.
- **2906/2906 integrity checks passed, 0 failures** -- `data/manifests/m1_integrity_report.json`. Nothing to investigate; the dataset is clean as distributed.
- Modality order (FLAIR/T1w/t1gd/T2w) and labels (0=background/1=edema/2=non-enhancing/3=enhancing) read directly from the real `dataset.json` and cross-checked against a direct NIfTI spot-check of `BRATS_001` -- upgraded from PARTIAL (M0) to VERIFIED.
- Frozen, stratified (by tumor-volume tertile), seeded (42) 70/15/15 split: **train=339, val=72, test=73**. Zero patient overlap and zero duplicate-content overlap between splits, confirmed programmatically (`verify_no_overlap`, `duplicate_content_detection`), not assumed. Split hash: `e0a597e6fb715d34ac3a288ebef16f48eb8bcaeaf7158f5f4b3dbcaa7997de7f`.
- Archive provenance: `data/raw/msd_task01/Task01_BrainTumour.tar`, SHA-256 `D423911308D2AE5396D9C6BF4FAD2B68CFDE2DD09044269DA9C0D639C22753C4` (no independently-published official hash exists to cross-check against; this is our own reference hash for future integrity re-verification).
- **Development-time exposure disclosed, not hidden**: `BRATS_001` (NIfTI structure spot-check) and `BRATS_020` (per-patient figure generation, picked as "largest tumor among the first 20 scanned") were both visually inspected *before* the split was frozen. Checked against the frozen split after the fact: **both landed in `train`**, not `val`/`test` -- no held-out-set exposure occurred. The split was not re-rolled to engineer this outcome; it is reported as found.
- Real figures (not synthetic) under `artifacts/m1/`: `BRATS_020_modalities.png`, `BRATS_020_tri_planar_overlay.png`, `tumor_class_distribution.png`, `tumor_volume_distribution.png` -- all visually reviewed, anatomy and distributions are plausible (edema >> tumor-core voxel counts; right-skewed tumor volumes), not just "didn't crash."
- Full test suite: **54/54 passed** (`tests/`).
- Manifest portability fixed: patient paths are relative to the repo root (POSIX separators), not absolute Windows paths -- required for a collaborator's checkout on a different OS/drive to resolve them.

## M1 progress log (updated as work lands, not just at closure)

- Research registry expanded: SegResNetVAE architecture audit against Myronenko 2018 (`docs/research/segresnet_vae_architecture_audit.md`) -- found MONAI's default `vae_estimate_std=False` does not match the paper's learned-variance KL term, fixed in `oncoscope/models/baseline/segresnet_vae_faithful.py`.
- Found `ConvertToMultiChannelBasedOnBratsClassesd` (used by the bundle's own `train.json`) does not exist in installed `monai==1.6.2` -- implemented the TC/WT/ET label conversion ourselves instead of assuming the documented pipeline still runs unmodified.
- Training pipeline implemented and smoke-tested: mixed precision, early stopping, checkpoint save/resume, GPU/throughput profiling, experiment-registry logging, tumor-aware patch sampling. Guarded so a real epoch budget requires `allow_full_run=True` explicitly -- cannot be triggered by running the Colab notebook top to bottom.
- autoPET acquisition deferred to M2 per explicit approval (2026-11-27) -- scope (whole-body PET/CT segmentation) is retained, only the M1 timing changed.
- MSD Task01_BrainTumour download in progress against the real object size confirmed in M0 (7,608,266,240 bytes) -- real-data validation/splits/figures land once it completes.

Rules carried forward from M0/CLAUDE.md: no fabricated evidence, no training until explicitly authorized, patient-level splits only, synthetic fixtures never counted as research results.
