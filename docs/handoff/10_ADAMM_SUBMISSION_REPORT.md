# 10. AdaMM Submission Report (primary methodology)

Factual submission documentation for the instructor-approved research
realignment (2026-12-05). This is the single entry point for grading;
every claim below links to the detailed document that backs it, rather
than duplicating content that would drift out of sync. **Numerical
results are left as PENDING** until `scripts/run_adamm_evaluation.py` /
`scripts/run_adamm_final_delivery.py` actually run against the completed
checkpoint -- see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md` for live
status. Nothing in this document claims a result that has not actually
been produced.

## 1. Problem statement

Brain tumor segmentation from multi-modal MRI (T1, T1Gd, T2, FLAIR) under
**missing-modality conditions** -- a clinically realistic scenario where
not every scan sequence is always acquired. The approved paper's solution
is a teacher-student knowledge-distillation architecture that remains
accurate even when some input modalities are absent at inference time.

## 2. Approved paper

**AdaMM**: "No Modality Left Behind: Adapting to Missing Modalities via
Knowledge Distillation for Brain Tumor Segmentation" -- DOI
10.1016/j.media.2026.104108, arXiv:2509.15017v2. Instructor-approved
2026-12-05, superseding the project's earlier MSD/SegResNet-VAE work
(now `legacy_reference_models`, not deleted -- see
`docs/research/00_registry.md`). No official code release has a LICENSE
file (checked directly, not assumed); this project re-implemented the
architecture from the paper's own equations rather than vendoring
unlicensed code -- see `docs/research/adamm_traceability.md` for the full
equation-to-code mapping and every disclosed interpretation ambiguity.

## 3. Dataset acquisition and verification

**Pretreat-MetsToBrain-Masks** (TCIA, DOI 10.7937/6be1-r748) -- brain
metastasis MRI, 200 patients, 1000 NIfTI files, 1.7GB. Full chain of
custody: `docs/handoff/ADAMM_DATASET_ACQUISITION.md` (manual Aspera
download, since TCIA's web portal cannot complete the transfer),
`docs/handoff/ADAMM_EXECUTION_PROGRESS.md` (MD5-verified at source AND
destination before the Downloads copy was removed). Validation:
`scripts/run_adamm_dataset_validation.py` -- 200/200 patients valid,
2002/2002 integrity checks passed (modality completeness, cross-modality
affine agreement, image-mask alignment, spacing, label integrity,
nonfinite values, duplicate content). **Real finding, not assumed**:
segmentation labels are `{0,1,2,3}`, not the BraTS2018 `{0,1,2,4}`
taxonomy the paper's own prose claims -- see
`oncoscope/preprocessing/adamm_transforms.py`'s module docstring.

## 4. Architecture

Teacher-student distillation with three paper-specified modules, built
from the paper's equations module-by-module, each independently tested:

- **GARM** (Graph-guided Adaptive Refinement Module) --
  `oncoscope/models/adamm/graph_module.py`, `backbone.py` (Adapter Bank,
  15 entries for the 15 non-empty 4-modality combinations).
- **BBDM** (Bi-Bottleneck Distillation Module) --
  `oncoscope/models/adamm/bbdm.py` (GSME global style matching +
  bottleneck discriminator adversarial loss).
- **LGRM** (Lesion-presence-Guided Reliability Module) --
  `oncoscope/models/adamm/lgrm.py` (presence classification, inference-
  time false-positive gating, presence-weighted Dice+BCE loss).
- **Joint model** -- `oncoscope/models/adamm/model.py` (`joint_loss`,
  Eq. 20). Full equation-to-code traceability, including every
  interpretation call made where the paper's own text was ambiguous:
  `docs/research/adamm_traceability.md`.

29/29 architecture-level unit tests passing (shape/gradient correctness
on synthetic tensors), confirmed again at the paper's real 160x192x168
resolution via `scripts/run_adamm_feasibility_probe.py` (which is how two
real non-cubic-reshape bugs in GARM and BBDM were found and fixed).

## 5. Preprocessing

`oncoscope/preprocessing/adamm_transforms.py` -- loads this dataset's
real on-disk layout (4 separate 3D NIfTI files per patient, not MSD's
single 4D file), MONAI-based orientation/spacing/intensity-normalization
pipeline, direct one-hot label conversion to the paper's NET/ED/ET
disjoint-region convention (simpler than MSD's composite TC/WT/ET, since
this dataset's 3 raw label values are already disjoint by construction).

## 6. Experimental protocol

- **Split**: no official split was found published anywhere searched --
  generated a deterministic, tumor-volume-tertile-stratified split
  (train=137, val=24, test=39; split hash
  `42d73885a9984c93ff0afc11ab02b1b6ee58f6928ae98b0a8f95afb9383aa8c8`,
  `data/manifests/pretreat_metstobrain_masks_splits.json`). 161/39 instead
  of the directive's exact 160/40 target, due to per-stratum rounding --
  disclosed, not hidden.
- **Held-out test set**: never touched by any training, evaluation-
  selection, or demonstration step in this project (enforced by code --
  `scripts/run_adamm_evaluation.py`, `run_adamm_main_training.py`, and
  `run_adamm_final_delivery.py` all only ever read `split["train"]` /
  `split["val"]`).
- **Teacher pretraining before distillation**: the directive's explicit
  requirement ("never rely on a randomly initialized frozen teacher") --
  `oncoscope/models/adamm/teacher_training.py`, since no AdaMM author
  checkpoint exists anywhere (checked directly: no GitHub releases, no
  checkpoint link on the repo page).

## 7. CPU optimization / reduced-budget adaptation

The paper's own protocol (400-1000 epochs, Tesla A800 GPU, 160x192x168
input) is **not reproduced faithfully** -- explicitly, by the deadline-
override directive's own instruction ("we cannot afford the original
paper's 1,000-epoch training schedule"). Real-data CPU benchmark
(`scripts/run_adamm_real_data_benchmark.py`): 64³=3.1s/step,
96³=8.6s/step, 128³=21.9s/step, clearly superlinear -- **64³ patches
selected** to maximize real optimizer updates within the authorized
6-hour CPU budget. Budget split 2.1h teacher pretraining (35%) / 3.9h
student distillation (65%), full 4 CPU threads, probe-then-extend epoch
counting (see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md` for the exact
launch command and live progress).

## 8. Application architecture

FastAPI backend (`oncoscope/api/main.py`), SQLAlchemy persistence
(`oncoscope/storage/db.py`, additive-migration discipline), real
sliding-window CPU inference (`oncoscope/inference/adamm_predict.py`,
reusing the already-tested MSD-track modality-loading/geometry-validation
code rather than duplicating it). `mode="adamm"` job submission is wired
end to end: upload -> explicit-or-inferred pipeline validation -> real
inference -> NET/ED/ET-aware measurements/slices/mesh/export. Full API
contract for the frontend (Codex): `docs/handoff/ADAMM_FRONTEND_INTEGRATION.md`.
Demonstration workflow and example-patient selection criteria (documented
up front, not chosen after seeing results): `docs/handoff/ADAMM_DEMONSTRATION_PLAN.md`.

## 9. Reproducibility instructions

1. `python scripts/run_adamm_dataset_validation.py` -- regenerates the
   manifest/split from the raw dataset (deterministic given the same
   dataset directory).
2. `powershell -File scripts\launch_adamm_training.ps1 -TotalHours 6.0 -PatchSize 64 -BaseChannels 16 -NThreads 4 -TeacherFraction 35`
   -- the exact command that launched the real run (PID 5980), detached
   so it survives the launching session ending.
3. `python scripts/run_adamm_final_delivery.py` once
   `artifacts/adamm_cpu/training_summary.json` exists -- runs the full
   evaluate/select/export/register/HTTP-verify/zip pipeline (see its own
   module docstring for the 12 steps); `--dry-run-structure-only` verifies
   steps 1-3 (training-completion check, checkpoint location, integrity)
   without requiring training to have finished, already confirmed working
   against the real in-progress checkpoints.
4. All architecture/training-mechanism tests: `pytest tests/test_adamm_*.py`.
   Full project regression suite: `pytest` (184 passed, 13 skipped
   real-data/real-checkpoint-gated, 0 failed as of the last confirmed run
   before this document -- see `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`
   for the exact count at each checkpoint).

## 10. Evaluation methodology

`scripts/run_adamm_evaluation.py` -- real full-volume sliding-window
inference (the exact function the backend deploys, not a separate
shortcut), across all 15 modality combinations, on the frozen validation
cohort only. Metrics: Dice, IoU, HD95, precision, recall (sensitivity),
FP/FN volume (voxel-level, `oncoscope.evaluation.metrics.per_region_voxel_metrics`)
plus lesion-level precision/recall/lesion counts
(`per_region_lesion_metrics`, prefixed `lesion_*` to avoid a key
collision with the voxel-level fields). Checkpoint selection criterion
(`scripts/run_adamm_final_delivery.py` steps 4-5): **mean NET/ED/ET Dice
on the complete-modality condition**, deliberately NOT the training
loop's own joint val_loss -- see section 11's audit finding on why that
metric is unsuitable. **Numerical results: PENDING real evaluation run**
(requires training to finish first).

## 11. Known limitations (disclosed, not hidden)

Full detail in `docs/handoff/ADAMM_TRAINING_AUDIT.md`; summarized here:

1. **Not a faithful reproduction of the paper's training schedule** --
   64³ patches and a few dozen epochs within a 6-hour CPU budget, not the
   paper's 160x192x168 / 400-1000-epoch / A800-GPU protocol. This is a
   disclosed, deadline-driven adaptation, not a claim of matching the
   paper's numbers.
2. **Modality-combination coverage is 1/15, not 15/15** -- the real
   training run's data loader hardcodes a single fixed missing-modality
   pattern for every step across all epochs (confirmed by direct code
   inspection, not assumed). 14 of the 15 Adapter Bank entries never
   receive gradient in this run and remain at random initialization.
   Inference requests for those 14 combinations should not be expected to
   produce meaningful segmentations from this particular trained
   checkpoint.
3. **The BBDM adversarial term's sign/optimizer design does not implement
   a real minimax game** -- a single joint optimizer minimizes a scalar
   that is correct in gradient direction for the discriminator but
   backwards for the student, and the term itself is unboundedly
   non-positive by construction. This is the confirmed, arithmetically-
   verified explanation for the large loss swings and occasional negative
   total loss observed during training. Not fixed in the running process
   (directive: do not modify the active training run); scoped as explicit
   follow-up work for a future training cycle.
4. **No official AdaMM checkpoint exists to validate numerical agreement
   against** -- this re-implementation's correctness is verified by
   shape/gradient tests and the paper's own equations, not by matching a
   reference implementation's outputs.
5. **VAE regularization is NOT reproduced** in the legacy reference
   models (carried over disclosure, unrelated to AdaMM itself but kept
   visible in `GET /model-registry`'s `legacy_reference_models` field so
   it isn't lost in the restructuring that happened alongside this
   realignment).

## 12. Final numerical results

**PENDING.** Will be filled in from `artifacts/adamm_cpu/evaluation_summary.json`
and `artifacts/adamm_cpu/selection_eval_*.json` once
`scripts/run_adamm_final_delivery.py` completes against the finished
training run. This section will not claim a number that script did not
actually produce.
