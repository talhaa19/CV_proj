# AdaMM Execution Progress

Tracks the instructor-approved research realignment (2026-12-05 directive: "ONCOSCOPE 3D — MANDATORY RESEARCH REALIGNMENT AND COMPLETE CPU EXECUTION"). Working alone, directly, no subagents (user instruction), on branch `main`.

## Current phase: AdaMM architecture re-implementation (dataset acquisition still blocked on user action)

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
