"""Preprocessing transforms for the Pretreat-MetsToBrain-Masks dataset
(AdaMM primary dataset, instructor-approved 2026-12-05). Mirrors
oncoscope.preprocessing.transforms's MSD pipeline pattern (reorder-safe
loading -> orient/resample/normalize -> label conversion -> tumor-aware
patch sampling), adapted for this dataset's real on-disk layout: four
SEPARATE 3D NIfTI files per patient (not one 4D file like MSD), and a
different, directly-verified label taxonomy.

Modality file-name convention (BraTS-MET native naming, confirmed from the
actual downloaded files): t1n=T1, t1c=T1Gd, t2w=T2, t2f=FLAIR, seg=mask.
Channel order used throughout this module: ["T1", "T1Gd", "T2", "FLAIR"] --
matches oncoscope.models.adamm's generic N_MODALITIES=4 (that package makes
no assumption about which 4 modalities or their order; this module is the
one place that convention is fixed for this dataset).

Label taxonomy (verified directly across all patients via
scripts/run_adamm_dataset_validation.py, not assumed from the paper's prose
or the BraTS-MET naming convention): background=0, and three non-overlapping
foreground classes {1, 2, 3} -- NOT BraTS2018's {1, 2, 4}. Converted here to
3 one-hot channels in oncoscope.models.adamm.lgrm's own (NET, ED, ET)
channel order: channel i = (raw_label == i + 1). This is a direct,
unambiguous split (each raw label maps to exactly one channel), unlike
MSD's convert_msd_brain_label_to_tc_wt_et, which builds overlapping
composite regions (WT/TC/ET) from BraTS2018's non-contiguous label values --
not needed here since this dataset's 3 classes are already disjoint and
contiguously numbered.
"""
from __future__ import annotations

import numpy as np
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    ConcatItemsd,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    Spacingd,
)

from oncoscope.preprocessing.transforms import tumor_aware_patch_sampling

PRETREAT_MODALITY_ORDER = ["T1", "T1Gd", "T2", "FLAIR"]
PRETREAT_MODALITY_SUFFIX = {"T1": "t1n", "T1Gd": "t1c", "T2": "t2w", "FLAIR": "t2f"}
PRETREAT_RAW_LABELS = (1, 2, 3)  # verified via direct inspection; background=0 implicit


def convert_pretreat_label_to_onehot(label: np.ndarray) -> np.ndarray:
    """label: (1, H, W, D) or (H, W, D) raw integer volume with values in
    {0,1,2,3}. Returns (3, H, W, D) float, channel i = (label == i+1) --
    matches oncoscope.models.adamm.lgrm.N_LESION_TYPES/LESION_TYPES order."""
    arr = np.asarray(label)
    if arr.ndim == 4:
        arr = arr[0]
    return np.stack([(arr == v).astype(np.float32) for v in PRETREAT_RAW_LABELS], axis=0)


class ConvertPretreatLabeld:
    """Dict-transform wrapper around convert_pretreat_label_to_onehot."""

    def __init__(self, keys=("label",)):
        self.keys = keys

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            d[key] = convert_pretreat_label_to_onehot(d[key])
        return d


def patient_files(patient_dir, patient_id: str) -> dict[str, str]:
    """Builds the LoadImaged-ready file-path dict for one patient directory,
    keyed by this module's modality names plus "label" for the segmentation."""
    from pathlib import Path

    patient_dir = Path(patient_dir)
    files = {name: str(patient_dir / f"{patient_id}-{suffix}.nii.gz") for name, suffix in PRETREAT_MODALITY_SUFFIX.items()}
    files["label"] = str(patient_dir / f"{patient_id}-seg.nii.gz")
    return files


def _base_load_and_normalize_steps(spacing: tuple) -> list:
    modality_keys = list(PRETREAT_MODALITY_SUFFIX.keys())
    return [
        LoadImaged(keys=modality_keys + ["label"]),
        EnsureChannelFirstd(keys=modality_keys, channel_dim="no_channel"),  # each modality file is a plain 3D volume
        EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),
        ConcatItemsd(keys=modality_keys, name="image", dim=0),  # stack into (4, H, W, D) in PRETREAT_MODALITY_ORDER
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ConvertPretreatLabeld(keys=("label",)),
    ]


def build_adamm_training_transforms(patch_size: int = 96, spacing: tuple = (1.0, 1.0, 1.0)) -> Compose:
    """Real training-time pipeline: load 4 separate modality files + the
    segmentation -> channel-first -> concat into one 4-channel image ->
    orient/resample/normalize -> this dataset's own label conversion ->
    tumor-aware patch sampling (reused unmodified from the MSD track --
    dataset-agnostic by design)."""
    return Compose([*_base_load_and_normalize_steps(spacing), tumor_aware_patch_sampling(roi_size=(patch_size, patch_size, patch_size))])


def build_adamm_deterministic_validation_transforms(patch_size: int = 96, spacing: tuple = (1.0, 1.0, 1.0)) -> Compose:
    """Deterministic sibling for per-epoch validation, same convention as
    oncoscope.preprocessing.transforms.build_deterministic_validation_transforms
    (M2-C audit-correction finding #7): CenterSpatialCropd instead of a
    fresh random crop every call, so validation Dice is comparable across
    epochs."""
    return Compose([*_base_load_and_normalize_steps(spacing), CenterSpatialCropd(keys=["image", "label"], roi_size=(patch_size, patch_size, patch_size))])
