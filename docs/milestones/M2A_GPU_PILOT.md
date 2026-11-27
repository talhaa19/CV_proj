# M2-A: Baseline GPU Pilot

Status as of 2026-11-27: **implementation and execution package ready; GPU execution itself has not happened.** This document is the evidence trail for that distinction -- everything below says explicitly which parts were run and verified here (CPU, real data where possible) versus which parts require you to actually run the Colab notebook.

## Scope

Prepare a faithful-baseline (Myronenko SegResNetVAE) training pipeline for GPU execution, audit it against the paper, QA it with CPU smoke tests, and benchmark compute feasibility -- without starting full-scale training or claiming GPU execution that didn't happen.

## Gate 2: faithful baseline architecture audit

See `docs/research/segresnet_vae_architecture_audit.md` for the full writeup. Summary of what changed/was found in this pass specifically:
- Precise, per-parameter-group gradient verification (encoder, decoder, and every VAE-exclusive layer individually) -- not just "some gradient exists." Includes a test proving what happens if `combine_losses()` is bypassed (VAE layers get `None` gradient, not just small).
- Patch-size vs. channel-width fidelity analysis: channel width (`init_filters=16`) matches the bundle exactly; patch size is a disclosed, compute-adapted deviation, and is mechanically non-transferable across sizes because the VAE's linear layers are sized from `input_image_size` at construction (verified: two models built at different patch sizes have different `vae_fc1.in_features` but identical `convInit` parameter shapes).
- All findings backed by tests in `tests/test_segresnet_vae_audit.py` (7/7 passing).

## Gate 3: CPU training-pipeline QA

`tests/test_training_quality_assurance.py`, 12/12 passing. Real findings, not just confirmations:
- **HausdorffDistanceMetric required `scipy`**, which was missing from the venv -- added and verified.
- **Empty-mask behavior differs by case**: both-empty returns `NaN` (Dice and HD95); one-sided-empty (prediction has foreground, ground truth doesn't) returns `+inf` for HD95, not `NaN`. Code that only filters `NaN` before averaging will have an `inf` silently poison the mean. `oncoscope.evaluation.metrics.safe_mean` filters both.
- **First overfitting-test design was wrong**: pure i.i.d. random-voxel noise as the target barely moved the loss in 40 steps -- not a gradient bug, but a CNN's own spatial inductive bias fighting memorization of a target with no spatial structure. Fixed by using a simple solid-cube target, which is representative of what an actual segmentation target looks like (spatially coherent), and the loss then dropped as expected.
- Sliding-window inference, deterministic eval, analytically-known Dice values, and a spacing round-trip (explicit double-resample, not MONAI's native `Invertd` machinery, which is not yet wired into this project -- flagged as a gap for whenever predictions need mapping back to native patient space).

## Gate 4: Colab execution package

`notebooks/M2A_Baseline_GPU_Pilot.ipynb`. **Not executed on a GPU** (none available in this environment). What WAS verified before finalizing it: the exact data-loading/transform pipeline used in the notebook's profiling cells (`LoadImaged -> EnsureChannelFirstd(channel_dim=-1) -> ConvertMSDBrainLabeld -> tumor_aware_patch_sampling`) was run against two real patients from this project's actual MSD manifest, on CPU, and produced the expected tensor shapes with no errors. The CUDA-specific path (AMP, GPU memory accounting, Drive staging, real throughput) is unverified and will be exercised for the first time whenever this notebook is actually run.

Covers all 13 requested capabilities: GPU/VRAM detection, pinned dependency install, commit-pinned repo clone, manifest-hash verification against M1's frozen split, dataset staging that avoids re-downloading the 7.6GB archive if already cached (locally or on Drive), portable (Windows/Linux) path resolution via `pathlib`, live modality/label verification against `dataset.json`, faithful-baseline instantiation (never the plain pretrained checkpoint), a bounded GPU profiling run on a fixed 8-patient train subset, sliding-window inference on one `val` patient, and persistent (Drive-backed) checkpoint + JSON execution evidence.

## Gate 5: compute feasibility benchmark

Included as a second section of the same notebook (avoids duplicating GPU-detection/staging boilerplate across two files). Sweeps `{64,96,128}^3 x {AMP on/off}` on a fixed, documented 5-patient train subset (never test), wrapped so an OOM at 128^3 is recorded rather than fatal. Records peak memory, iterations/sec, data-loading overhead, estimated epoch duration (scaled to the real 339-patient train split), validation-inference duration, and checkpoint size. **No configuration is recommended in this document or the notebook** -- Gate 5 explicitly requires recommending only after real profiling numbers exist, and none do yet.

## Gate 6: autoPET acquisition preparation

See `docs/research/autopet_acquisition_plan.md`. Summary: official nnU-Net baseline weights confirmed present (MIT license) in `lab-midas/autoPET`; required SUV/CT preprocessing identified; **no preprocessed-NIfTI direct download exists** (DICOM + manual conversion only); the CC BY 4.0 "defaced" access point is the right target, but this session could not confirm whether the public NBIA REST API's image-download endpoints serve that copy versus the controlled original, so no pixel data was pulled -- exact manual TCIA Data Retriever steps are documented for you to run instead; positive (501) and negative (513) cases both confirmed available in the same public release; and a structural finding that **no publicly-acquirable autoPET subset can serve as data the official baseline has provably never seen**, since the public release is the baseline's own training data and the true test set is private. autoPET acquisition remains deferred to M2 proper; this is preparation only.

## What requires your manual involvement

1. **Running `notebooks/M2A_Baseline_GPU_Pilot.ipynb` on an actual Colab GPU runtime.** Upload/open it in Colab, select a GPU runtime, and run top to bottom. It will clone the repo, verify the frozen split, stage the dataset, profile the faithful baseline, run sliding-window inference on one validation patient, run the Gate 5 benchmark sweep, and save all evidence to your Google Drive under `oncoscope3d/data/m2a_execution_evidence/`.
2. **autoPET pilot acquisition**, if you want it before M2 proper: install the NBIA Data Retriever, select the "Images - Defaced" access point (not "Images") for the FDG-PET-CT-Lesions collection, pick ~5-10 patients (mixing positive and negative cases), export a `.tcia` manifest, download, then run `lab-midas/TCIA_processing`'s conversion scripts. Exact steps in `docs/research/autopet_acquisition_plan.md`.

Report back (or share the Drive evidence folder) once the notebook has actually run, and the next session can pick a training configuration from the real benchmark numbers.
