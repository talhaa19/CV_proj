# Myronenko 2018 — "3D MRI Brain Tumor Segmentation Using Autoencoder Regularization"

- Citation: Myronenko, A. (2018). 3D MRI brain tumor segmentation using autoencoder regularization. *International MICCAI Brainlesion Workshop*, Springer, Cham. [arXiv:1810.11654](https://arxiv.org/abs/1810.11654)
- Context: winning method, BraTS 2018 segmentation task.

## Core methodology

An encoder-decoder segmentation network (asymmetrically larger encoder) with a **second decoder branch added only during training**: a variational autoencoder (VAE) that reconstructs the *input image* from the encoder's bottleneck features. This branch regularizes the encoder toward representations good for reconstruction (a denser signal than segmentation labels alone) and is discarded at inference, so it costs nothing at deployment.

## Verified finding: MONAI's downloadable checkpoint does NOT use this branch

MONAI ships **two different classes** in `monai.networks.nets` (confirmed by reading `.venv-py314-smoketest/Lib/site-packages/monai/networks/nets/segresnet.py` directly):
- `SegResNet` — plain encoder-decoder, no VAE branch.
- `SegResNetVAE(SegResNet)` — adds the VAE branch (`vae_nz`, `vae_estimate_std`, `vae_default_std` params); its docstring explicitly cites this exact paper (arXiv:1810.11654).

The `MONAI/brats_mri_segmentation` bundle's actual training config (`configs/train.json`, read directly from the HF repo) instantiates:
```json
"network_def": {"_target_": "SegResNet", "blocks_down": [1,2,2,4], "blocks_up": [1,1,1], "init_filters": 16, "in_channels": 4, "out_channels": 3, "dropout_prob": 0.2}
```
— plain `SegResNet`, trained with `DiceLoss` only. **No VAE branch, no reconstruction term.** The bundle's own README phrase — "utilized a similar approach described in [Myronenko 2018]" — means it reuses the encoder/decoder block topology, not the paper's namesake contribution.

## Implication for OncoScope's "primary baseline"

Two options, not to be conflated:
1. **Reference checkpoint** = MONAI's pretrained `SegResNet` (as downloaded). Fast to get running, but is not what the paper title describes, and carries the BraTS2018 patient-overlap risk below.
2. **Faithful research implementation** = train MONAI's `SegResNetVAE` from scratch, ourselves, with the VAE reconstruction loss added to `DiceLoss`, on our own patient-level split. This is what would actually test Myronenko's claim.

Both can coexist in `oncoscope/models/baseline/`, but any report MUST label which one produced which numbers.

## Additional verified finding: the bundle's own documented transform doesn't exist in current MONAI

`configs/train.json` applies `ConvertToMultiChannelBasedOnBratsClassesd` to convert raw labels into TC/WT/ET. Grepped the entire installed `monai==1.6.2` package for "brats" (case-insensitive): **zero matches, anywhere.** This transform does not exist in the version we actually have installed and verified working. Implemented the equivalent conversion ourselves (`oncoscope/preprocessing/transforms.py::convert_msd_brain_label_to_tc_wt_et`, tested in `tests/test_preprocessing.py`) rather than assuming the bundle's documented pipeline still runs unmodified on a current MONAI install. Mapping used (from the bundle's own README definitions of TC/WT/ET): TC = labels {2,3}, WT = labels {1,2,3}, ET = label {3}.

## Other config facts worth preserving

- Input: 4 channels, order **T1c, T1, T2, FLAIR**, resampled to 1x1x1mm, cropped to 224x224x144 for training.
- Output: **3 overlapping binary channels** (TC, WT, ET) via `ConvertToMultiChannelBasedOnBratsClassesd`, not the raw 4-class label map — validate raw labels *before* this transform, not after.
- Expects `monai.data.load_decathlon_datalist` + a `configs/datalist.json` — directly compatible with MSD's own `dataset.json` format.
- Trained on 285 BraTS2018 volumes, bundle authors' own split: 200 train / 42 val / 43 test. Reported Dice: TC 0.8559, WT 0.9026, ET 0.7905, avg 0.8518 (non-deterministic per their own note, due to trilinear interpolation).
- Needs >=16GB GPU memory to train.

## Patient-overlap risk (carried over from M0, now sharper)

BraTS2018's 285-volume cohort almost certainly overlaps with MSD Task01_BrainTumour (BraTS2016/17-derived) and with current BraTS2023-2025 data, since BraTS cohorts accumulate year over year. Neither the bundle card nor the paper publishes an exact patient-ID list, so this can't be confirmed or ruled out from public information. **Do not report the pretrained checkpoint's performance on MSD/BraTS data as independent generalization evidence** — use it only for integration/sanity tests, per the project's own instruction.
