# Research Reference Registry

Status legend: VERIFIED (directly confirmed from a primary source) · PARTIAL (plausible, not fully primary-source-confirmed) · BLOCKED (unavailable).

## Primary reference (instructor-approved, 2026-12-05 — supersedes the group's own prior picks below)

| # | Role | Reference | Status | Checkpoint/code | License |
|---|---|---|---|---|---|
| 0 | **Primary methodology** | Zhu, Chen, Chen, Jiang, Zhou, Wang, Qin, Wang, Tian, "No Modality Left Behind: Adapting to Missing Modalities via Knowledge Distillation for Brain Tumor Segmentation" (**AdaMM**), *Medical Image Analysis* 112, Article 104108 (2026). [DOI:10.1016/j.media.2026.104108](https://doi.org/10.1016/j.media.2026.104108) · author-accepted manuscript: [arXiv:2509.15017v2 (HTML)](https://arxiv.org/html/2509.15017v2) | VERIFIED (read directly, Method §3.1-3.4 + Experiments §4.1-4.3, 4.5 captured in full) | [github.com/Quanato607/AdaMM](https://github.com/Quanato607/AdaMM) — **no LICENSE file present** (confirmed: GitHub detects none, no license badge on repo page) → re-implementing from the paper's own equations/architecture description in this project's own code, not copying/vendoring the official repo's source, per CLAUDE.md's redistribution-permission rule | Paper (arXiv copy): CC BY-NC-ND (Elsevier sharing policy, stated on the manuscript itself) — informs citation/quoting discipline, not code reuse, since no code was copied. Repo: unlicensed (all-rights-reserved by default) |

**Primary dataset (same instructor directive):** Ramakrishnan et al., "A Large Open Access Dataset of Brain Metastasis 3D Segmentations on MRI with Clinical and Imaging Feature Information" (Pretreat-MetsToBrain-Masks), *Scientific Data* 11 (2024). [DOI:10.1038/s41597-024-03021-9](https://doi.org/10.1038/s41597-024-03021-9) · dataset DOI [10.7937/6be1-r748](https://doi.org/10.7937/6be1-r748), [TCIA collection page](https://www.cancerimagingarchive.net/collection/pretreat-metstobrain-masks/). 200 patients, 4 MRI modalities (T1, T1Gd, T2, FLAIR) + expert segmentation masks, NIfTI, CC BY 4.0, ~1.7GB. **Acquisition status: BLOCKED pending manual action** — see `docs/handoff/ADAMM_DATASET_ACQUISITION.md` (confirmed via direct inspection: TCIA's download requires the IBM Aspera Connect desktop client; the web-only Faspex portal cannot complete the transfer — "Package content is not available" with no non-Aspera fallback found).

This dataset is explicitly the one AdaMM's own paper evaluates on (§4.1.3) — not a project-chosen substitute. Its label taxonomy follows BraTS 2018 (NET/ED/ET-style regions per the paper); it must NOT be mislabeled as a glioma (BraTS) cohort — these are brain **metastasis** cases, a clinically distinct population, even though the segmentation-region naming convention is shared for comparability.

## Legacy/supplementary references (group's own prior picks, M0 gate 2026-11-27 — retained as historical record, no longer primary)

None of these were instructor-assigned. They were the project's own chosen anchor references before the 2026-12-05 instructor realignment to AdaMM above. The MSD-based SegResNet/distillation work built against them (M1 through M2-C) is preserved as legacy/historical evidence, not evidence of reproducing AdaMM.

| # | Role | Reference | Status | Checkpoint/code | License |
|---|---|---|---|---|---|
| 1 | Primary brain MRI baseline | Myronenko, "3D MRI Brain Tumor Segmentation Using Autoencoder Regularization", MICCAI BrainLesion Workshop 2018. [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) | VERIFIED | [MONAI/brats_mri_segmentation](https://huggingface.co/MONAI/brats_mri_segmentation) — **does not implement the paper's VAE regularization**, see `myronenko_2018_segresnet_vae.md` | Apache-2.0 (bundle) |
| 2 | Missing-modality / distillation reference | Liu et al., "M3AE: Multimodal Representation Learning for Brain Tumor Segmentation with Missing Modalities", AAAI 2023. [arXiv:2303.05302](https://arxiv.org/abs/2303.05302) | VERIFIED (paper identity/method) · PARTIAL (checkpoint) | [github.com/ccarliu/m3ae](https://github.com/ccarliu/m3ae) — pretrained weights not confirmed | repo license not checked |
| 3 | Whole-body PET/CT baseline | Gatidis, Früh, Fabritius et al., "Results from the autoPET challenge on fully automated lesion segmentation in oncologic PET/CT imaging", *Nature Machine Intelligence* 6, 1396-1405 (2024). [DOI:10.1038/s42256-024-00912-9](https://doi.org/10.1038/s42256-024-00912-9) | VERIFIED | [github.com/lab-midas/autoPET](https://github.com/lab-midas/autoPET) -> `nnUNet_baseline/weights.zip` **confirmed present in repo tree** | MIT (repo) |

## Reference for the spatial-refinement contribution (2026-12-06)

| # | Role | Reference | Status | Checkpoint/code | License |
|---|---|---|---|---|---|
| 4 | Prior art for connected-component post-processing (`docs/research/spatial_refinement_contribution.md` section 8) | Isensee et al., "nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation", [arXiv:1809.10486](https://arxiv.org/abs/1809.10486); journal version: Isensee et al., *Nature Methods* (2021) | VERIFIED (method behaviour: "remove all but the largest connected component" per class, kept only when cross-validation improves; read in the preprint and in nnU-Net v2's `nnunetv2/postprocessing/remove_connected_components.py`) · PARTIAL (journal volume/pages not re-opened) | not used: no nnU-Net code or weights in this project | n/a (cited only) |

## Supplementary candidates (not yet selected — see supplementary_candidates.md)

Surveyed to cover the sub-problems the primary 3 references don't fully address: feature distillation (beyond M3AE's own self-distillation stage) and false-positive reduction. Artifact reduction turned up only general reviews, no segmentation-pipeline-specific anchor yet — open gap, flagged honestly rather than papered over.

## Key finding: reference #1's checkpoint does not match the paper's namesake method

See `myronenko_2018_segresnet_vae.md` for the full evidence. Treat "MONAI SegResNet checkpoint" and "Myronenko's autoencoder-regularized method" as two *different* things in any write-up. A faithful reproduction of reference #1 requires training MONAI's separate `SegResNetVAE` class from scratch — the downloadable checkpoint is not that.

## Patient-overlap note (applies to references #1 and #2)

Both the MONAI checkpoint and M3AE were trained/evaluated on BraTS2018 (M3AE also BraTS2020) cohorts. Neither publishes patient-ID lists. BraTS cohorts accumulate year-over-year, so overlap with MSD Task01_BrainTumour (BraTS2016/17-derived) or current BraTS2023-2025 data is a real, unresolved risk — not confirmed, not ruled out. Do not report either checkpoint's performance on MSD/BraTS-derived data as independent generalization evidence.
