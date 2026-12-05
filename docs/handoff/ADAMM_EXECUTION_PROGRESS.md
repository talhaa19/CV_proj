# AdaMM Execution Progress

Tracks the instructor-approved research realignment (2026-12-05 directive: "ONCOSCOPE 3D — MANDATORY RESEARCH REALIGNMENT AND COMPLETE CPU EXECUTION"). Working alone, directly, no subagents (user instruction), on branch `main`.

## Current phase: REAL TRAINING RUNNING (launched 2026-12-05 09:19, 6-hour budget, deadline Sunday Dec 6)

## 2026-12-05 later session: dataset acquired, real training launched

Dataset acquisition unblocked: the user completed the manual Aspera Connect
download. Located at `C:\Users\Administrator\Downloads\PKG - Pretreat-MetsToBrain-Masks\`,
verified complete (200/200 patients, 1000/1000 files, 0 leftover
`.partial`/`.aspera-ckpt` transfer markers, 1.7GB).

**Relocation (directive section 3)**: verified all 1000 files against the
official `Pretreat-MetsToBrain-Masks.sums` MD5 checksum file at the source
BEFORE moving anything; copied (cross-drive) to
`data/raw/pretreat_metstobrain_masks/`; re-verified all 1000 files against
the same checksums AT THE DESTINATION; only then removed the Downloads
copy. Zero verification failures at either point.

**Real finding, not assumed**: segmentation labels are `{0,1,2,3}` across
every patient (directly inspected, not guessed from the BraTS-MET naming
convention) -- NOT BraTS2018's `{0,1,2,4}` the paper's own prose claims
("label taxonomy follows BraTS 2018"). Documented in
`oncoscope/preprocessing/adamm_transforms.py`, not silently "corrected" to
match the paper's claim.

**Validation + manifest + split (directive section 4/6)**:
`scripts/run_adamm_dataset_validation.py` -- 200/200 patients valid,
2002/2002 checks passed (modality completeness, cross-modality affine
consistency, image-mask alignment, spacing, label integrity, nonfinite
values, duplicate content), zero failures. No official split found
published anywhere read -- generated a deterministic, disclosed,
tumor-volume-tertile-stratified split: **train=137, val=24, test=39**
(161 dev / 39 test -- 1 off the directive's exact 160/40 target due to
per-stratum rounding, disclosed not hidden). Split hash
`42d73885a9984c93ff0afc11ab02b1b6ee58f6928ae98b0a8f95afb9383aa8c8`.

**Real preprocessing pipeline**: `oncoscope/preprocessing/adamm_transforms.py`
-- loads this dataset's actual on-disk layout (4 separate 3D files per
patient, not MSD's single 4D file), direct one-hot label split (3 disjoint
contiguous classes, simpler than MSD's composite-region conversion). 7/7
tests passing, including a genuine real-NIfTI-file pipeline smoke test.

**Teacher pretraining module**: `oncoscope/models/adamm/teacher_training.py`
-- directive's explicit requirement ("never rely on a randomly initialized
frozen teacher"): no AdaMM checkpoint exists anywhere (confirmed earlier),
so the teacher is trained from scratch (segmentation BCE+Dice loss, no
distillation) before being frozen for student distillation. Same
resumable-checkpoint/safety-gate conventions as the rest of this project.
3/3 tests passing.

**Real-data CPU benchmark** (directive's deadline-override section 3):
`scripts/run_adamm_real_data_benchmark.py`, genuine train-split patients,
not synthetic tensors: 64³=3.1s/step, 96³=8.6s/step, 128³=21.9s/step --
clear superlinear scaling. **Selected 64³** to maximize meaningful
optimizer updates within the 6-hour deadline-constrained budget, per the
directive's own stated priority.

**Feasibility gate (directive section 9)**: a fast (~3 min) end-to-end
sanity run of the full two-phase orchestration script at tiny scale (2
patients, ~0.05h budget) confirmed: finite losses throughout, teacher
genuinely trained and its best checkpoint correctly loaded before student
training began, student distillation ran against that genuinely-trained
(not random) frozen teacher, no crashes. Sanity-run artifacts (log/CSV/
checkpoints) deleted before the real launch so they don't contaminate the
real run's scientific record.

**REAL TRAINING LAUNCHED**: `scripts/run_adamm_main_training.py` via
`scripts/launch_adamm_training.ps1`, genuinely detached from this Claude
Code session (PowerShell `Start-Process`, survives this session ending or
hitting a usage limit):
- **PID**: 16632
- **Launch command**: `powershell -File scripts\launch_adamm_training.ps1 -TotalHours 6.0 -PatchSize 64 -BaseChannels 16 -NThreads 4 -TeacherFraction 35`
- **Structured log**: `artifacts/adamm_cpu/training.log`
- **Live per-step JSONL**: `artifacts/adamm_cpu/training_progress.jsonl`
- **Checkpoint dir**: `data/manifests/checkpoints/adamm/` (teacher_main_last/best.pt, student_main_last/best.pt)
- **Monitor**: `Get-Content 'artifacts\adamm_cpu\training.log' -Wait -Tail 20`
- **Safe interrupt**: `Stop-Process -Id 16632` (checkpoints save periodically; resumable)
- Budget split: 2.1h teacher pretraining (35%) + 3.9h student distillation (65%), using the full 137-patient train split and 24-patient val split, never touching the 39 held-out test patients.
- Confirmed started correctly: log shows the real split counts (137/24/39) and correct budget computation on launch.

## 2026-12-05, mid-training update: backend integration done in parallel with training

While the real training run (PID 16632) executes in the background, the
following was built and tested directly against the *architecture and
plumbing* (not yet against a real trained checkpoint, since none exists
yet) -- done in parallel per the deadline-override directive's explicit
instruction not to spend the whole remaining budget on training alone:

11. **`oncoscope/inference/adamm_predict.py`**: real sliding-window AdaMM
    inference adapter (`run_adamm_inference`, `AdaMMCheckpointRegistry`,
    `detect_missing_modalities`) -- reuses the existing modality-loading
    and geometry-validation code from the legacy inference path rather
    than duplicating it. 3/3 tests (real-data mechanism tests, not
    checkpoint-dependent).
12. **`oncoscope/models/adamm/deployment.py`**: `export_teacher_deployment_state_dict` /
    `export_student_deployment_state_dicts` -- splits the training
    bundle's prefixed state dict into separate, strict-validated
    deployment files; the discriminator is deliberately never exported
    (training-only). 3/3 tests.
13. **Backend API wiring** (`oncoscope/api/main.py`, `oncoscope/storage/db.py`):
    `mode="adamm"` job submission now dispatches to real AdaMM inference,
    fails explicitly (not silently) when no checkpoint is registered yet,
    and persists results with a new `model_variant` column plus
    `net_voxels`/`ed_voxels`/`et_voxels` (additive, nullable -- legacy rows
    unaffected). `/model-registry` and `/capabilities` restructured to
    report AdaMM as `primary_methodology`. **Real bug found and fixed**:
    `/validate` only recognized the legacy MSD modality names, so an
    AdaMM-labeled study with all 4 real files would have been reported as
    "all modalities missing" -- now checks both naming conventions.
    2 new focused API tests + 2 pre-existing tests updated for the new
    response shape (same assertions, new field names, not weakened).
14. **`docs/handoff/ADAMM_FRONTEND_INTEGRATION.md`** written for Codex:
    documents the modality order difference, the disjoint NET/ED/ET vs
    legacy overlapping WT/TC/ET convention (explicitly flags this as
    **not yet resolved** for shared-UI rendering, not silently assumed),
    the real `/validate` bug and fix, and that `mode="adamm"` submission
    is wired end-to-end.
- Full project suite re-confirmed clean after this work: **184 passed, 13 skipped (real-data/real-checkpoint-gated), 0 failed.**
- Committed as `3c12afa`, pushed to `origin/main`.

**Training status at this checkpoint** (09:50): teacher-pretraining phase,
epoch 1/11 of ~11, step ~131/137, loss trending down within epoch
(1.6→1.3 range per step, noisy per-batch but the epoch-level trend is
downward since epoch 0's late steps were also in the 1.3-1.6 band).
Process confirmed alive (`Get-Process -Id 16632`), ~95% CPU utilization
sustained, RSS well under the measured feasibility ceiling (~700-960MB
vs the 6GB safety bound). No crashes, no NaN/inf losses observed in the
log so far.

## 2026-12-05, "PREPARE FINAL DELIVERY WHILE TRAINING CONTINUES" checkpoint (13:26)

Training status: student distillation, epoch 11/23, healthy (~95-100%
CPU, RSS 700-1100MB, no crashes). Work done in parallel, all read-only
with respect to the running process:

15. **Scientific audit written**: `docs/handoff/ADAMM_TRAINING_AUDIT.md`
    -- confirmed teacher pretraining genuinely completed and correctly
    loaded; confirmed two real bugs explaining the volatile/occasionally-
    negative student loss (BBDM's adversarial term is unboundedly
    non-positive by construction; a single joint optimizer does not
    implement a real minimax game for student vs. discriminator);
    confirmed checkpoint selection by joint val_loss is not scientifically
    appropriate; confirmed modality-combination coverage is 1/15, not
    15/15 (hardcoded, and the removed modality is mislabeled in a
    comment). None of this was fixed in the running process.
16. **Evaluation pipeline rewritten**: `scripts/run_adamm_evaluation.py`
    now calls the real deployment inference function (full-volume
    sliding-window, not a 64^3 crop), evaluates all 15 combinations, adds
    lesion-level metrics, checkpoint-hash provenance, and a markdown
    table + chart. Deployment-export + checkpoint-loading mechanism
    confirmed working via a small (1-patient, 1-thread) dry run against
    the real in-progress checkpoint before being stopped early (full
    15x24 evaluation correctly deferred until training finishes, per the
    directive's own resource-management instruction).
17. **Backend gaps closed**: `Study.pipeline` (explicit "legacy"/"adamm"
    selection, eliminates the FLAIR-only validation ambiguity); fixed a
    real bug where AdaMM-named uploads were rejected outright by the
    upload endpoint's modality whitelist; `variant=adamm` accepted on the
    viewer endpoints; fixed a real bug where adamm job submission could
    be blocked by the unrelated legacy-baseline-checkpoint gate. 37/37
    tests in test_api_v1.py passing.
18. **Final delivery automation written**: `scripts/run_adamm_final_delivery.py`
    -- the directive's 12-step pipeline (verify completion -> locate ->
    verify integrity -> evaluate/select -> export/register -> launch
    backend -> real HTTP demo -> figures -> final zip), failing explicitly
    on any missing artifact, selecting the deployment checkpoint by real
    Dice (not the pathological joint val_loss). `--dry-run-structure-only`
    confirmed working against the real checkpoints.
19. **Demonstration plan + consolidated submission report written**:
    `docs/handoff/ADAMM_DEMONSTRATION_PLAN.md` (documented, pre-committed
    example-patient selection criteria -- not chosen after seeing
    results) and `docs/handoff/10_ADAMM_SUBMISSION_REPORT.md` (single
    entry point covering all factual sections the directive asked for;
    numerical results explicitly left PENDING).
- Resource management: a background full-test-suite run and an
  evaluation dry run were both stopped mid-flight once they measurably
  slowed training's own per-step timing (steps stretched from ~20-25s to
  ~35-45s) -- training throughput recovered immediately after.
- Commits this checkpoint: `3c12afa`, `dbe99cc`, `9fb14f9`, `cb465c4`,
  `77663f6`, `16d28e5` -- all pushed to `origin/main`.

## Remaining work (planned, not yet started)

- Monitor training to completion (or to the 6h budget limit).
- Real evaluation on the val cohort (`scripts/run_adamm_evaluation.py`, already written, reuses the existing dataset-agnostic `oncoscope.evaluation.metrics`, not yet run against a real checkpoint since training hasn't produced one yet).
- Export real deployment checkpoints once training produces them, and register them at the paths `_adamm_student_available()` checks.
- Real end-to-end HTTP workflow verification with the real trained checkpoint (create study -> upload -> validate -> submit adamm job -> results -> slices -> measurements -> mesh -> export).
- Final regression suite re-run + final deliverables zip.

## Completed

1. **Stopped prior MSD-based overnight CPU work at a safe checkpoint** (directive §0) — nothing was mid-write when the pivot arrived; the last MSD-track commits (`afc8642` and earlier) are a clean stopping point. That track is now legacy/historical, not abandoned mid-edit.
2. **Studied the AdaMM paper directly** (not secondhand) — fetched and read the arXiv author-accepted-manuscript HTML in full: Method §3.1 (Bi-Bottleneck Distillation Module: GSME + teacher-student discriminator, Eq. 1-4), §3.2 (Graph-guided Adaptive Refinement Module: Adapter Bank + GraphNet3D graph-node alignment + cross-graph GCN/GAT enhancement + feature reprojection, Eq. 5-14), §3.3 (Lesion-Presence-Guided Reliability Module: auxiliary lesion-presence classification branch, probability-weighted Dice + BCE loss, Eq. 15-19), §3.4 (joint loss = MSE distillation + BBDM + LGRM, Eq. 20), §4.1 (datasets: BraTS2024/2018 + Pretreat-MetsToBrain-Masks, all 80/20 split), §4.2 (experiment config: Tesla A800, PyTorch 2.4.1, batch=1, 400 epochs BraTS2024 / 1000 epochs BraTS2018+Pretreat-MetsToBrain-Masks, Adam lr 1e-4→1e-5, input 160×192×168, decoder NOT shared between teacher/student), §4.3 (Dice/IoU/Sensitivity/HD95 definitions), §4.5.1-4.5.2 (ablation: removing BBDM/GARM/LGRM each measurably hurts Dice/HD95; τ=0.8 graph-adjacency threshold is the tuned default).
3. **Inspected the official repo** (github.com/Quanato607/AdaMM) — confirmed no LICENSE file (GitHub shows no license detection, no releases). Decision: re-implement the architecture from the paper's own equations in this project's own code, not vendor/copy the official repo's source — see `docs/research/00_registry.md` for the reasoning.
4. **Investigated dataset acquisition directly** (not assumed) — clicked through TCIA's real download flow in a live browser session. Confirmed: Aspera Connect desktop client is genuinely required; the Faspex web portal cannot complete the transfer on its own ("Package content is not available", no HTTP fallback, no direct file URLs exposed in any network request). **BLOCKED pending the user's manual download on their own machine** — exact steps in `docs/handoff/ADAMM_DATASET_ACQUISITION.md`.
5. **Updated documentation**: `docs/research/00_registry.md` (AdaMM + Pretreat-MetsToBrain-Masks as primary, legacy references demoted, not deleted), `CLAUDE.md` (primary methodology/dataset section, no-subagents instruction, branch note), this file, and the dataset-acquisition doc.
6. **MSD dataset and all MSD-derived zip packages removed** (user's explicit instruction, 2026-12-05, after the new dataset's acquisition was already confirmed blocked -- not a violation of the directive's "verify new dataset acquired first" rule, since this was the user's direct, explicit override of that default caution, not an autonomous decision). Removed, with exact paths/sizes inventoried first:
   - `data/raw/msd_task01/` (15GB, including `Task01_BrainTumour.tar` inside it -- no separate redundant copy existed elsewhere)
   - `TZ_CV_Proj_2/oncoscope3d_drive_training_package.zip` (4.77GB, the full 484-patient GPU training package)
   - `OneDrive/Desktop/OncoScope3D_Final_GPU_Package.zip` (2.66GB), `OncoScope3D_Correction_Patch_v2.zip` (290KB), `OncoScope3D_Final_GPU_Training.ipynb` (55KB), `OncoScope3D_GPU_Instructions.txt` (11KB) -- the M2-C GPU package deliverables
   - Total recovered: ~19.7GB on the D: drive alone (confirmed via `df -h` before/after: 32GB -> 51GB free), plus the Desktop files on C:.
   - **Preserved, deliberately not touched**: `data/manifests/*.json` (dataset provenance/hashes/splits -- the directive's own "preserve provenance records" rule), `artifacts/m1/`, `artifacts/m2a/`, `artifacts/m2b/` (historical experiment figures/results, not raw data), the git-tracked `notebooks/OncoScope3D_Final_GPU_Training.ipynb` and `scripts/build_*`/`generate_*` (reusable/historical code, not datasets), and `data/checkpoints/monai_brats_mri_segmentation/model.pt` (an independently-acquired pretrained reference checkpoint, not MSD-derived).
   - Nothing git-tracked was touched (`data/raw/` is gitignored, confirmed via `git ls-files` before deleting); `TZ_CV_Proj_2` is not a git repo at all.

## Completed (continued) -- architecture re-implementation

7. **AdaMM architecture fully re-implemented** under `oncoscope/models/adamm/`, module by module, each committed and pushed separately with its own correctness tests before moving to the next (same discipline as every prior milestone in this project):
   - `backbone.py`: Encoder3D (init conv + 3 stride-2 downsampling stages), AdapterBank (15 independent lightweight residual adapters, one per non-empty modality combination), Decoder3D (U-Net-style, not shared between teacher/student). 6/6 tests.
   - `graph_module.py`: GARM -- GraphNet3D (graph-node alignment, Eq. 5-6), CrossGraphEnhancement (Eq. 7-8), GraphRefinementAndReprojection (Eq. 9-14, thresholded cosine adjacency + joint GAT + voxel reprojection). 6/6 tests.
   - `bbdm.py`: GSME (global style matching, Eq. 1-2), BottleneckDiscriminator + adversarial loss (Eq. 3), combined BBDM loss (Eq. 4). 7/7 tests. **Real bug found and fixed**: the shared teacher-bottleneck anchor leaked gradient into the teacher through the student-side computation (fixed with an explicit `.detach()`).
   - `lgrm.py`: LesionPresenceHead (Eq. 15), presence gating (Eq. 16), disagreement weighting (Eq. 17), weighted Dice + BCE loss (Eq. 18-19). 6/6 tests.
   - `model.py`: AdaMMTeacher, AdaMMStudent, and `joint_loss` (Eq. 20) tying everything together. 4/4 integration tests. **Real bug found and fixed**: LGRM's probability volume (from an intermediate decoder stage) was never resized to the ground truth's full resolution before computing Dice -- a genuine shape-mismatch crash.
   - **One documented (not a bug) finding**: with random/untrained features, GARM's thresholded (tau=0.8) cross-graph adjacency is provably empty (cosine similarity between random high-dimensional vectors essentially never exceeds 0.8), so two specific parameter groups receive exactly zero gradient at cold start. Confirmed by direct inspection, documented in `graph_module.py`'s own docstring, explicitly carved out (not silently ignored) in the test suite.
   - 29/29 AdaMM-specific tests passing; full project suite re-run after each module to confirm no regression to the existing (now-legacy) M1-M2-C work.
8. **Paper-to-code traceability matrix** written: `docs/research/adamm_traceability.md` -- every equation mapped to its code, every interpretation/ambiguity stated plainly, every "VERIFIED" claim scoped honestly (shape/gradient correctness on synthetic tensors, not numerical agreement with the unavailable official implementation, not a trained model).
9. **CPU feasibility probe at the paper's actual 160x192x168 resolution** (directive §10-11's explicit request): `scripts/run_adamm_feasibility_probe.py`, memory-safety-bounded (hard 6GB RSS ceiling, since this machine runs other concurrent sessions). Real result: single forward+backward pass completes in 53.1s, peak RSS ~5.19GB (measured during forward, the true peak -- not the smaller post-backward figure). **Found and fixed two more real bugs** this resolution's non-cubic bottleneck exposed that synthetic cubic-only tests had missed: GARM's reprojection and BBDM's GSME pooling both assumed a cubic spatial shape via a cube-root-of-voxel-count guess; both now reshape/pool using the real source tensor's own actual shape. 31/31 AdaMM tests passing after the fix (two new non-cubic regression tests added). **Scientific implication, stated plainly**: at this measured cost, the paper's own 1000-epoch schedule across ~160 patients is roughly 2.3h/epoch -- not remotely feasible on this hardware; a reduced schedule is required once real training is possible.

## Completed (continued) -- training loop

10. **Resumable training loop written**: `oncoscope/models/adamm/training.py` -- `AdaMMTrainableBundle` (wraps student+lesion_head+discriminator so the existing `save_checkpoint`/`load_checkpoint` work unmodified; the frozen teacher is deliberately excluded from checkpointing since it never changes), `train_step` (one real optimizer step through `joint_loss`), `run_adamm_training` (the same `max_smoke_epochs`/`allow_full_run` safety gate as every other training entry point in this project, per-step `on_step` progress callback, incrementally-flushed CSV history, best/last checkpoint separation, patience-based early stopping, full resume support). 5/5 new tests passing: refuses real epochs without explicit authorization, trains and records history, **resumes at the correct epoch with prior history preserved** (verified across two separate process instances, not just in-memory), saves best and last checkpoints separately, and a real epoch measurably moves encoder parameters. Full project suite re-confirmed clean after this addition too.

CPU-compatibility audit: confirmed via direct grep (not assumed) -- zero `.cuda()`/GPU-only AMP calls anywhere in `oncoscope/models/adamm/`.

Checkpoint investigation (author-provided AdaMM weights): checked directly (not assumed) -- confirmed **no checkpoint exists**: no GitHub Releases, no mention of "checkpoint" anywhere on the repo's README page, same outcome as M3AE in the prior cycle. Training will start from scratch (random init) once the dataset arrives.

## In progress / next

## Not started (blocked or sequenced after the above)

- Dataset download, verification, manifest generation, split — blocked on the user's manual Aspera step.
- Feasibility pilot, overnight training, evaluation, deployment, backend integration, end-to-end demo — all depend on having real data; architecture code is written and unit-tested, but no real training claim will be made until real data exists.

## Blockers

1. **Pretreat-MetsToBrain-Masks acquisition** — requires the user's own Aspera Connect download (see `docs/handoff/ADAMM_DATASET_ACQUISITION.md`). Not automatable from this environment.
2. **AdaMM author checkpoint availability** — CONFIRMED unavailable (checked directly: no releases, no checkpoint link anywhere on the repo page). Training will start from scratch once data exists.

## Commits this cycle (chronological)

- `51d7f1a`, `2a0872e`, `d656687`, `afc8642` — tail end of the (now legacy) MSD/CPU-overnight track, stopped cleanly before the pivot.
- `0c22c93` — research realignment documentation: registry, CLAUDE.md, this file, dataset-acquisition doc.
- `1bbbf3b` — GARM re-implementation + tests.
- `a99613d` — backbone (encoder/decoder/Adapter Bank) + tests.
- `e056986` — BBDM re-implementation + tests (includes the teacher-gradient-leak fix).
- `4e54dd5` — LGRM re-implementation + tests.
- `51eaf8c` — joint model wiring + `joint_loss` + integration tests (includes the LGRM-resize-shape-mismatch fix).
- (this checkpoint) — traceability matrix, this progress update.

## Checkpoint (2026-12-05) — independent audit correction gate

A live student training run (PID 5980, worker; PID 16632 launcher) was
**stopped deliberately** at epoch ~12/23, per an explicit deadline-optimized
recovery decision: a second, independent audit of commit `8e0fa66`
confirmed the training approach had real, structural defects (below) that
additional epochs would not fix, so continuing the run to completion would
only waste the remaining time budget on checkpoints with the same bugs.
Before stopping it, every checkpoint/log/history file from that run was
preserved to `artifacts/adamm_cpu/legacy_defective_student_run/` (copies,
not moves — the originals at `data/manifests/checkpoints/adamm/` are also
untouched). The teacher checkpoint (`teacher_main_best.pt`, genuinely
trained, 11 epochs, monotonic loss decrease) was not touched and is reused
as-is for the corrected continuation.

**Confirmed and fixed this cycle** (full detail, root cause, changed files,
and regression tests in `docs/handoff/ADAMM_TRAINING_AUDIT.md`'s new
Addendum section):

1. Missing-modality sampling hardcoded to 1/15 combinations → balanced
   round-robin sampler (`combination_sampling.py`), 21 new tests.
2. Single shared optimizer over student+discriminator corrupted the
   discriminator's own objective → two separately-optimized steps in
   `training.py::train_step` (parameter isolation via
   `requires_grad_(False)` during the student's step), new tests in
   `test_adamm_bbdm.py` and `test_adamm_training.py`.
3. Checkpoint selection by joint val_loss (dominated by the adversarial
   term, not segmentation quality) → `run_adamm_final_delivery.py` already
   selected by real Dice on the 'complete' condition (step 4/5); unchanged
   this cycle, confirmed still correct.
4. LGRM/logits training-inference mismatch (the deployed `logits` tensor
   had no direct ground-truth gradient) → added BCE+soft-Dice segmentation
   term in `joint_loss`, new test in `test_adamm_model.py`.
5. `--max-combinations 1` silently selected T1-only, not complete →
   explicit `--conditions` selector + assertion in
   `run_adamm_final_delivery.py`.
6. Final delivery script claimed a "full evaluation" that nothing invoked
   → added `step_evaluate_selected_checkpoint_full`.
7. Presence-gating "center crop" was actually the volume's first corner →
   `_global_context_view` (whole-volume trilinear downsample), new tests
   in `test_adamm_predict.py`.
8. Independent sigmoid thresholding could overlap NET/ED/ET → argmax-style
   `_decode_mutually_exclusive_masks`, new tests.
9. HD95 computed without real spacing, silently mislabeled `_mm` → optional
   `spacing` parameter threaded through to real per-patient spacing, key
   name now reflects `_mm` vs `_vox`; new `test_evaluation_metrics.py`
   with an anisotropic-spacing regression test.
10. Evaluation was not resumable by checkpoint hash → `run_adamm_evaluation.py`
    now loads/skips already-completed `(patient, condition)` rows keyed by
    `checkpoint_sha256`.
11. Mid-epoch resume semantics (always jumps to the next full epoch,
    discarding partial-epoch optimizer-update progress) — **documented as
    a known limitation, not fixed this cycle** (deadline trade-off; low risk
    in practice since this project's own runs so far have never been
    interrupted mid-epoch).
12. Final results ZIP packaged only a handful of docs, never the actual
    checkpoint weights, training histories, or hash provenance → `step12_compile_final_zip`
    now packages exported teacher/student/lesion_head weights, training-history
    CSVs, the adapter-usage ledger, the full evaluation CSV/summary, and a
    `provenance.json` manifest (sha256 of every packaged checkpoint); fails
    explicitly if a required checkpoint is missing. New
    `test_adamm_final_delivery.py`.

**Not yet done this cycle**: launching the corrected student-training run
itself (the fixes above are implemented and tested, but the stopped run's
epochs were produced by the OLD, buggy code — a fresh, explicitly-labeled
corrected run is still required before any trained-model claim can be made
about student performance). `student_main_best.pt`/`student_main_last.pt`
at `data/manifests/checkpoints/adamm/` are still the OLD (pre-fix, defective)
run's weights; do not treat them as evidence of the corrected approach.

## Checkpoint (2026-12-05, corrected training launched)

Built `scripts/run_adamm_student_corrected_training.py`: a student-ONLY
entry point (does not retrain the teacher) that loads
`teacher_main_best.pt` strictly and freezes it, builds a fresh
student/lesion_head/discriminator from documented seed `20261206`, and
trains with the corrected two-optimizer loop and the new Dice-based
checkpoint-selection criterion (see `training.py`'s changes, same commit).
Also replaced `training.py`'s best-checkpoint/patience criterion (was raw
joint val_loss, confirmed dominated by the adversarial/GSME terms -- see
`ADAMM_TRAINING_AUDIT.md` §3c) with real per-region validation Dice
(NET/ED/ET), under a FIXED validation protocol (the val loader's
combination sampler is reset before every validation pass, so the same
val patient always sees the same missing-modality combination across
epochs) -- and added a separate checkpoint saved at every completed epoch
boundary, given the project's still-unresolved mid-epoch-resume
limitation (item 11).

**Correctness gate** (`run_correctness_gate`, real data, 15 real train
patients, 64^3 patches, run before every launch of this script): ALL 8
checks passed --
teacher parameters unchanged after training steps; student parameters
actually moved; discriminator parameters actually moved (its own
separation step); direct segmentation supervision present and finite
every step; all gradients finite; every one of the 15 modality
combinations routes to exactly its own adapter with zero cross-talk; all
15 combinations received at least one real optimizer update in the
pilot; checkpoint export + strict re-load round-trip succeeded for both
student and teacher. Mean real step time at the production config
(patch_size=64, base_channels=16, 4 threads): **2.8-3.0s/step**.

**Launched**: detached process via
`scripts/launch_adamm_student_corrected_training.ps1 -TotalHours 3.0`.
Launcher PID 16560 (PowerShell `Start-Process` stub), real Python worker
PID **8592** (same two-process pattern as the prior run). Probe epoch
(discarded weights, timing-only) took 10.7 min over all 137 train
patients -> real run budgeted for up to **16 total epochs** within the
3.0h window. `run_id=student_corrected` throughout --
checkpoints/history/adapter-usage files are all named distinctly from
both the archived `student_main_*` (defective) and the discarded
`student_corrected_probe_*` files. Logs:
`artifacts/adamm_cpu/student_corrected_training.log` (structured),
`artifacts/adamm_cpu/student_corrected_training_progress.jsonl`
(per-step), `artifacts/adamm_cpu/student_corrected_training_history.csv`
(per-epoch, including per-region val Dice).

First real epoch (epoch 0) result: val_dice=0.077 (NET=0.068, ED=0.128,
ET=0.030) -- low, as expected after one epoch on a hard segmentation
task (the teacher itself needed 11 epochs), not zero/garbage. `best.pt`
was still improving through at least epoch 3 as of this checkpoint.

**Known cosmetic (non-blocking) issue**: the probe epoch and the real
run's epoch 0 are both logged into the same
`student_corrected_training_history.csv` with no run-id/phase column
distinguishing them (first `epoch=0` row = probe, discarded; second =
real, retained) -- same pre-existing pattern already documented for
`teacher_training_history.csv`'s probe/main duplication above. Does not
affect correctness; account for it when reading the CSV.

Updated `scripts/run_adamm_final_delivery.py` to point at this corrected
run's checkpoints (`student_corrected_best.pt`/`_last.pt`) and summary
(`training_summary_corrected.json`) instead of the archived defective
run's files, per the directive's explicit "do not accidentally select
the archived defective student" requirement.

**Not yet done**: evaluation of the corrected checkpoint(s) once training
completes/is stopped, final-delivery pipeline run, backend
registration/demo, frontend-facing demo assets. `frontend/` has
uncommitted in-progress changes from elsewhere in this repo (not this
session's work) -- left untouched, per the directive's "no frontend
modifications" instruction.

## Checkpoint (2026-12-05, "FINAL ADAMM BACKEND INTEGRATION CLOSURE" directive)

Codex pushed the frontend implementation (`5dd30c0`) and its verification
(`48c56ac`, `docs/handoff/FINAL_FRONTEND_VERIFICATION.md`) while the
corrected student training run (worker PID 8592, `run_id=student_corrected`)
was still live. That verification document's "Model-readiness behavior and
backend dependencies" section listed 6 concrete, source-confirmed backend
gaps left for Claude -- items 1-7 and 10 of the directive below map onto
exactly those gaps. Completed directly, with the training process left
completely untouched throughout (verified: `--dry-run-structure-only` and the
new CPU-contention guard below both exercised live, training unaffected):

1. **CRITICAL -- AdaMM missing-modality validation** (`oncoscope/api/main.py::validate_study`):
   previously required ALL four of T1/T1Gd/T2/FLAIR present for an AdaMM
   study, which defeats the entire purpose of the Adapter Bank. Now accepts
   any nonempty combination, rejecting only an empty combination or a real
   geometry/malformed-file failure (reuses
   `oncoscope.inference.predict._load_separate_modalities`'s existing
   cross-modality shape/affine/finite checks -- cheap I/O, not inference).
   Covered by a new parametrized test over all 15 real nonempty
   combinations, an all-missing rejection test, a bad-geometry rejection
   test, and a job-submission acceptance test for an incomplete study
   (inference monkeypatched, no added CPU load).
2. **Job-result/export semantics**: `get_job_result`/`export_json` now
   return `model_variant` and genuine NET/ED/ET voxel counts for AdaMM jobs
   instead of always reporting TC/WT/ET; legacy jobs unaffected.
3. **Historical MRI source retrieval**: new
   `GET /api/v1/studies/{study_id}/files/{file_id}/source` endpoint, with
   study/file ownership checks and an independent storage-root containment
   re-check at read time; `get_study` now also exposes each file's sha256
   so the frontend's existing (previously backend-value-less) source-
   identity verification in `frontend/src/anatomy.tsx` has something real
   to compare against.
4. **Model readiness**: `_adamm_model_readiness()` replaces plain
   checkpoint-existence checks with a real
   unavailable/available/trained/evaluated state (architecture strict-load
   verification, training-completion signal, evaluation-artifact signal),
   mtime-cached so the frontend's 30s readiness/capabilities polling
   doesn't repeatedly re-deserialize the checkpoint. `capabilities()` keeps
   returning the exact literal `"available"` string the frontend's
   new-analysis page gates on, adding `adamm_inference_state` additively.
5. **Research metadata**: `dataset-summary`, `robustness-results`, and
   `model-provenance` previously served ONLY historical MSD Task01
   artifacts. Each now additively exposes real Pretreat-MetsToBrain-Masks
   dataset info, the frozen split counts/hash (from the real
   `dataset_validation_summary.json`/`pretreat_metstobrain_masks_splits.json`),
   and AdaMM checkpoint provenance -- without renaming/removing any
   existing field `frontend/src/research.tsx` already reads.
6. **Comprehensive experiment artifact**
   (`scripts/run_adamm_final_delivery.py::build_comprehensive_experiment_artifact`):
   replaces registering just the small best-vs-last `selection_eval_*.json`
   with one structured artifact containing the corrected student's and
   teacher's real training histories, actual adapter optimizer-update
   counts, full per-patient evaluation rows and per-condition aggregates
   (from the selected checkpoint's full evaluation), checkpoint SHA-256
   hashes at every stage, the gating configuration used, the exact
   validation cohort, and the metric/Dice conventions needed to interpret
   the numbers. `teacher_by_condition` stays `None` (never fabricated)
   unless a real teacher evaluation (item 8, below) has actually been run.
   Also fixed two stale filename references
   (`student_training_history.csv`/`adapter_usage_counts.json`) that
   pointed at the archived-defective run's own files instead of the
   corrected run's.
7. **Evaluation cache keying** (`scripts/run_adamm_evaluation.py`): the
   resumable CSV cache was keyed only on checkpoint SHA-256 -- re-running
   the same checkpoint under a different roi_size/base_channels/lesion-
   gating setting would have silently reused stale rows. Added
   `inference_config_key()` as a second cache-key axis; a pre-fix row with
   no config-key column is correctly treated as not cached, never as a
   wildcard match.
10. **Training-CPU contention guard**: added
    `_corrected_training_process_is_running()` (a `psutil` process-command-
    line scan, not a file-existence heuristic) and wired it into
    `step1_verify_training_completion` -- the real delivery pipeline now
    refuses to proceed while the corrected training script is still live,
    independent of whether a stale summary file happens to exist.
    `--dry-run-structure-only` (meant to run alongside live training) is
    unaffected -- verified both paths live against the actually-running
    training process.

**Explicitly NOT done** (correctly deferred, both genuinely CPU/training-
gated per the directive's own item 8/9 and its closing "no repeated
training" constraint):
- Item 8: a bounded teacher-vs-student evaluation on the predetermined
  validation cohort, and measuring one real full-volume inference's actual
  runtime before committing to any larger benchmark.
- Item 9: final delivery verification (both complete- and missing-modality
  real HTTP inference; empty-region mesh handling; NIfTI/JSON/GLB export
  checks) -- needs a deployed, evaluated checkpoint and a free CPU, neither
  of which exist yet while the corrected training run is still in progress.

Backend test suite (`tests/test_api_v1.py`,
`tests/test_adamm_final_delivery.py`, `tests/test_adamm_evaluation_cache.py`)
passing throughout (63 tests at the last checkpoint in this section);
commits `8384915`, `e46ae9b`, `b4676f2` pushed to `main`. `frontend/` left
completely untouched, per the directive's "no frontend modifications"
instruction.
