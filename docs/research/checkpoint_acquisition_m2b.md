# M2-B checkpoint acquisition (CPU-first cycle)

## Acquired: MONAI/brats_mri_segmentation (plain SegResNet, pretrained reference model)

- Source: https://huggingface.co/MONAI/brats_mri_segmentation, commit `370f7f9d062745fbac445e7fe6d6616d35df04ec`.
- Files downloaded to `data/checkpoints/monai_brats_mri_segmentation/`: `model.pt` (18,840,620 bytes), `LICENSE`, `metadata.json`, `train.json`, `inference.json`.
- `model.pt` SHA-256: `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`.
- License: Apache License 2.0 (full text in `LICENSE`) — redistribution and local use permitted.
- Total download: 18.8 MB, well within the 2 GB cap.

### Architecture compatibility — VERIFIED

`model.load_state_dict(sd, strict=True)` against `oncoscope.models.baseline.segresnet_reference.build_reference_segresnet()` succeeds with **zero missing, zero unexpected keys** (see `tests/test_checkpoint_compat.py`). This is a strict, non-silent check — no parameters were dropped or ignored. 4,702,227 parameters.

### Modality order and labels — VERIFIED, reconciled

`metadata.json`'s `network_data_format.inputs.image.channel_def`: `{0: T1c, 1: T1, 2: T2, 3: FLAIR}`. This is exactly `MONAI_BUNDLE_MODALITY_ORDER = ["T1gd", "T1w", "T2w", "FLAIR"]` already defined in `oncoscope/preprocessing/transforms.py` (T1c and T1gd are the same contrast-enhanced sequence, named differently by convention). The project's `reorder_channels()` function was already written to convert from `MSD_BRAIN_MODALITY_ORDER = ["FLAIR", "T1w", "T1gd", "T2w"]` (the MSD `dataset.json` order) to this bundle order — no new reconciliation work was needed, it was anticipated at M1.

Output channel_def: `{0: Tumor core, 1: Whole tumor, 2: Enhancing tumor}` — matches this project's `convert_msd_brain_label_to_tc_wt_et()` channel order (TC, WT, ET) exactly.

### Classification: pretrained reference model, not a faithful reproduction

Per `docs/research/myronenko_2018_segresnet_vae.md` and `segresnet_vae_architecture_audit.md` (M1/M2-A), this checkpoint is the **plain SegResNet** backbone from the MONAI bundle's `train.json` — it has no VAE branch and was not trained with Myronenko 2018's learned-variance KL regularization term. It is loaded into `segresnet_reference.py` (already labeled non-faithful in that file's own docstring), never into `segresnet_vae_faithful.py`. The faithful VAE reproduction remains untrained (no checkpoint exists or is claimed for it) — IMPLEMENTED BUT UNTESTED for training results, as before M2-B.

Do not cite this checkpoint's inference results as evidence for or against Myronenko 2018's actual method — it exercises a different (simpler) architecture that the paper's ablations also report on, but the published numbers are not this checkpoint's numbers.

### Training-data provenance / overlap — unresolved, disclosed

MONAI's bundle README states training on "the BraTS 2018 dataset" (the same underlying scans MSD Task01_BrainTumour repackages for its own Task01 challenge). This project's frozen `train/val/test` split is over MSD Task01 patient IDs (`BRATS_###`), not BraTS2018 patient IDs, and no patient-ID crosswalk between the two naming/release schemes was found in either dataset's public documentation. **Overlap between this checkpoint's original training set and this project's held-out `val`/`test` patients cannot be ruled out.** Per CLAUDE.md and the M1 leakage-discipline rules: any inference run with this checkpoint on `val`/`test` patients in this project is labeled **overlap-uncertain**, not independent generalization evidence. This applies to all Task 2/3 results below.

## Investigated, not acquired: M3AE and autoPET

- `github.com/ccarliu/m3ae`: repo contains training/inference *code* only (`model/`, `train_18.py`, `pretrain.py`, `test_18_smu.py`) — no `.pt`/`.pth`/`.ckpt` release artifact in the repo tree or a GitHub Releases page. **BLOCKED** — no downloadable checkpoint exists to acquire; would require actually running `pretrain.py`/`train_18.py`, which is real training, not authorized this cycle.
- `github.com/lab-midas/autoPET`: repo contains `nnUNet_baseline/` and `uNet_baseline/` as *code* (data conversion + training scripts), no shipped weights file in the tree. **BLOCKED** for the same reason, consistent with `docs/research/autopet_acquisition_plan.md`'s existing finding that autoPET acquisition is a manual-data, not manual-checkpoint, problem.

Both remain deferred; whole-body PET/CT functionality is marked unavailable in the API (Task 7).
