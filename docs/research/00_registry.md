# Research Reference Registry

Status legend: VERIFIED (directly confirmed from a primary source) · PARTIAL (plausible, not fully primary-source-confirmed) · BLOCKED (unavailable).

None of these were instructor-assigned — confirmed directly by the project owner (2026-11-27, M0 gate). They are the project's own chosen anchor references, proposed "subject to instructor approval where required."

| # | Role | Reference | Status | Checkpoint/code | License |
|---|---|---|---|---|---|
| 1 | Primary brain MRI baseline | Myronenko, "3D MRI Brain Tumor Segmentation Using Autoencoder Regularization", MICCAI BrainLesion Workshop 2018. [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) | VERIFIED | [MONAI/brats_mri_segmentation](https://huggingface.co/MONAI/brats_mri_segmentation) — **does not implement the paper's VAE regularization**, see `myronenko_2018_segresnet_vae.md` | Apache-2.0 (bundle) |
| 2 | Missing-modality / distillation reference | Liu et al., "M3AE: Multimodal Representation Learning for Brain Tumor Segmentation with Missing Modalities", AAAI 2023. [arXiv:2303.05302](https://arxiv.org/abs/2303.05302) | VERIFIED (paper identity/method) · PARTIAL (checkpoint) | [github.com/ccarliu/m3ae](https://github.com/ccarliu/m3ae) — pretrained weights not confirmed | repo license not checked |
| 3 | Whole-body PET/CT baseline | Gatidis, Früh, Fabritius et al., "Results from the autoPET challenge on fully automated lesion segmentation in oncologic PET/CT imaging", *Nature Machine Intelligence* 6, 1396-1405 (2024). [DOI:10.1038/s42256-024-00912-9](https://doi.org/10.1038/s42256-024-00912-9) | VERIFIED | [github.com/lab-midas/autoPET](https://github.com/lab-midas/autoPET) -> `nnUNet_baseline/weights.zip` **confirmed present in repo tree** | MIT (repo) |

## Supplementary candidates (not yet selected — see supplementary_candidates.md)

Surveyed to cover the sub-problems the primary 3 references don't fully address: feature distillation (beyond M3AE's own self-distillation stage) and false-positive reduction. Artifact reduction turned up only general reviews, no segmentation-pipeline-specific anchor yet — open gap, flagged honestly rather than papered over.

## Key finding: reference #1's checkpoint does not match the paper's namesake method

See `myronenko_2018_segresnet_vae.md` for the full evidence. Treat "MONAI SegResNet checkpoint" and "Myronenko's autoencoder-regularized method" as two *different* things in any write-up. A faithful reproduction of reference #1 requires training MONAI's separate `SegResNetVAE` class from scratch — the downloadable checkpoint is not that.

## Patient-overlap note (applies to references #1 and #2)

Both the MONAI checkpoint and M3AE were trained/evaluated on BraTS2018 (M3AE also BraTS2020) cohorts. Neither publishes patient-ID lists. BraTS cohorts accumulate year-over-year, so overlap with MSD Task01_BrainTumour (BraTS2016/17-derived) or current BraTS2023-2025 data is a real, unresolved risk — not confirmed, not ruled out. Do not report either checkpoint's performance on MSD/BraTS-derived data as independent generalization evidence.
