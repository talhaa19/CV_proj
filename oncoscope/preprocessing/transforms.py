"""Preprocessing transforms -- resampling, channel-order enforcement, intensity
normalization. Thin wrappers around MONAI so the channel-order mismatch
described in docs/research/myronenko_2018_segresnet_vae.md can't happen
silently (MSD's own order differs from the MONAI bundle's expected order).
"""
from __future__ import annotations

from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    Orientationd,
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
