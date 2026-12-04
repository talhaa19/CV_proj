# AdaMM Execution Progress

Tracks the instructor-approved research realignment (2026-12-05 directive: "ONCOSCOPE 3D — MANDATORY RESEARCH REALIGNMENT AND COMPLETE CPU EXECUTION"). Working alone, directly, no subagents (user instruction), on branch `main`.

## Current phase: research realignment + unblocked preparation (dataset acquisition blocked on user action)

## Completed

1. **Stopped prior MSD-based overnight CPU work at a safe checkpoint** (directive §0) — nothing was mid-write when the pivot arrived; the last MSD-track commits (`afc8642` and earlier) are a clean stopping point. That track is now legacy/historical, not abandoned mid-edit.
2. **Studied the AdaMM paper directly** (not secondhand) — fetched and read the arXiv author-accepted-manuscript HTML in full: Method §3.1 (Bi-Bottleneck Distillation Module: GSME + teacher-student discriminator, Eq. 1-4), §3.2 (Graph-guided Adaptive Refinement Module: Adapter Bank + GraphNet3D graph-node alignment + cross-graph GCN/GAT enhancement + feature reprojection, Eq. 5-14), §3.3 (Lesion-Presence-Guided Reliability Module: auxiliary lesion-presence classification branch, probability-weighted Dice + BCE loss, Eq. 15-19), §3.4 (joint loss = MSE distillation + BBDM + LGRM, Eq. 20), §4.1 (datasets: BraTS2024/2018 + Pretreat-MetsToBrain-Masks, all 80/20 split), §4.2 (experiment config: Tesla A800, PyTorch 2.4.1, batch=1, 400 epochs BraTS2024 / 1000 epochs BraTS2018+Pretreat-MetsToBrain-Masks, Adam lr 1e-4→1e-5, input 160×192×168, decoder NOT shared between teacher/student), §4.3 (Dice/IoU/Sensitivity/HD95 definitions), §4.5.1-4.5.2 (ablation: removing BBDM/GARM/LGRM each measurably hurts Dice/HD95; τ=0.8 graph-adjacency threshold is the tuned default).
3. **Inspected the official repo** (github.com/Quanato607/AdaMM) — confirmed no LICENSE file (GitHub shows no license detection, no releases). Decision: re-implement the architecture from the paper's own equations in this project's own code, not vendor/copy the official repo's source — see `docs/research/00_registry.md` for the reasoning.
4. **Investigated dataset acquisition directly** (not assumed) — clicked through TCIA's real download flow in a live browser session. Confirmed: Aspera Connect desktop client is genuinely required; the Faspex web portal cannot complete the transfer on its own ("Package content is not available", no HTTP fallback, no direct file URLs exposed in any network request). **BLOCKED pending the user's manual download on their own machine** — exact steps in `docs/handoff/ADAMM_DATASET_ACQUISITION.md`.
5. **Updated documentation**: `docs/research/00_registry.md` (AdaMM + Pretreat-MetsToBrain-Masks as primary, legacy references demoted, not deleted), `CLAUDE.md` (primary methodology/dataset section, no-subagents instruction, branch note), this file, and the dataset-acquisition doc.
6. **Did NOT delete or quarantine the MSD dataset/packages** — correctly following the directive's own safety rule (no irreversible deletion before the new dataset is acquired and validated). Nothing removed yet.

## In progress / next

- Re-implementing GARM, BBDM, LGRM as new modules under `oncoscope/models/adamm/`, with CPU correctness tests on synthetic tensors (shapes matching the paper's described dimensions) — this does not need the real dataset to start, same pattern as the M2-B/M2-C distillation work's own bounded correctness tests.
- Paper-to-code traceability matrix (directive §8) — will be written alongside the implementation, not after, so each module's doc comment can point at its exact equation number.
- Checkpoint investigation (author-provided AdaMM weights) — not yet checked; next step.
- CPU-compatibility audit of the new implementation (no accidental `.cuda()`, GPU-only AMP, etc.) — straightforward given this is being written CPU-first from the start, but will be explicitly verified, not assumed.

## Not started (blocked or sequenced after the above)

- Dataset download, verification, manifest generation, split — blocked on the user's manual Aspera step.
- Feasibility pilot, overnight training, evaluation, deployment, backend integration, end-to-end demo — all depend on having real data; architecture code can be written and unit-tested first, but no real training claim will be made until real data exists.

## Blockers

1. **Pretreat-MetsToBrain-Masks acquisition** — requires the user's own Aspera Connect download (see `docs/handoff/ADAMM_DATASET_ACQUISITION.md`). Not automatable from this environment.
2. **AdaMM author checkpoint availability** — not yet investigated (next step); likely similar outcome to M3AE in the prior cycle (no releases published on the repo), but will be checked directly, not assumed.

## Commits this cycle (chronological)

- `51d7f1a`, `2a0872e`, `d656687`, `afc8642` — tail end of the (now legacy) MSD/CPU-overnight track, stopped cleanly before the pivot.
- (this checkpoint) — research realignment documentation: registry, CLAUDE.md, this file, dataset-acquisition doc.
