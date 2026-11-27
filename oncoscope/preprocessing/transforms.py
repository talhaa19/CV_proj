"""Preprocessing transforms -- resampling, channel-order enforcement, intensity
normalization. Thin wrappers around MONAI so the channel-order mismatch
described in docs/research/myronenko_2018_segresnet_vae.md can't happen
silently (MSD's own order differs from the MONAI bundle's expected order).
"""
from __future__ import annotations

import numpy as np
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    Spacingd,
)

MSD_BRAIN_MODALITY_ORDER = ["FLAIR", "T1w", "T1gd", "T2w"]
MONAI_BUNDLE_MODALITY_ORDER = ["T1gd", "T1w", "T2w", "FLAIR"]  # T1c == T1gd; bundle's own order


def reorder_channels(data: dict, from_order: list[str], to_order: list[str]) -> dict:
    """Explicit channel reindexing -- never rely on positional convention
    between two sources that disagree on modality order."""
    if set(from_order) != set(to_order):
        raise ValueError(f"modality sets differ: {from_order} vs {to_order}")
    index_map = [from_order.index(name) for name in to_order]
    reordered = dict(data)
    reordered["image"] = data["image"][index_map]
    return reordered


def standard_preprocessing(spacing: tuple = (1.0, 1.0, 1.0)) -> Compose:
    return Compose(
        [
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ]
    )


def convert_msd_brain_label_to_tc_wt_et(label) -> np.ndarray:
    """label: raw MSD Task01_BrainTumour values (0=background, 1=edema,
    2=non-enhancing tumor, 3=enhancing tumor), any spatial shape, optionally
    with a leading size-1 channel axis. Returns a (3, *spatial) float array:
    TC (tumor core = labels 2+3), WT (whole tumor = labels 1+2+3),
    ET (enhancing tumor = label 3 only) -- per the MONAI bundle's own README
    definitions of these three regions.

    MONAI historically shipped ConvertToMultiChannelBasedOnBratsClassesd for
    exactly this purpose (referenced by brats_mri_segmentation's own
    train.json), but it is absent from the installed monai==1.6.2 -- grepped
    the full installed package for "brats" case-insensitively, zero matches.
    Implemented here rather than assuming the bundle's documented config
    still runs unmodified on a current MONAI install.
    """
    label = np.asarray(label)
    if label.ndim > 0 and label.shape[0] == 1:
        label = label[0]
    tc = np.isin(label, [2, 3])
    wt = label > 0
    et = label == 3
    return np.stack([tc, wt, et], axis=0).astype(np.float32)


class ConvertMSDBrainLabeld:
    """Dict-transform wrapper around convert_msd_brain_label_to_tc_wt_et."""

    def __init__(self, keys=("label",)):
        self.keys = keys

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            d[key] = convert_msd_brain_label_to_tc_wt_et(d[key])
        return d


def tumor_aware_patch_sampling(
    roi_size: tuple = (224, 224, 144), pos: float = 1, neg: float = 1, num_samples: int = 1
) -> RandCropByPosNegLabeld:
    """Biases patch sampling toward tumor-containing regions instead of
    uniform random crops -- most of a brain/whole-body volume is background,
    so a plain random crop would waste most training steps on empty patches.
    pos:neg controls the sampling ratio (pos=neg=1 means roughly half the
    crops are centered on a positive voxel)."""
    return RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=roi_size,
        pos=pos,
        neg=neg,
        num_samples=num_samples,
    )
