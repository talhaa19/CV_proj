"""Tests for channel reordering and label conversion -- the two places a
silent modality/label mismatch could corrupt training without raising an
error (see docs/research/myronenko_2018_segresnet_vae.md).
"""
from __future__ import annotations

import numpy as np
import torch

from oncoscope.preprocessing.transforms import (
    MONAI_BUNDLE_MODALITY_ORDER,
    MSD_BRAIN_MODALITY_ORDER,
    ConvertMSDBrainLabeld,
    convert_msd_brain_label_to_tc_wt_et,
    reorder_channels,
)


def test_reorder_channels_from_msd_to_bundle_order():
    # channel i filled with value i, so reordering is checkable by value
    image = torch.stack([torch.full((2, 2, 2), float(i)) for i in range(4)])
    data = {"image": image}
    reordered = reorder_channels(data, MSD_BRAIN_MODALITY_ORDER, MONAI_BUNDLE_MODALITY_ORDER)

    # MSD order: FLAIR=0, T1w=1, T1gd=2, T2w=3; bundle order: T1gd, T1w, T2w, FLAIR
    expected_values = [2.0, 1.0, 3.0, 0.0]
    for i, expected in enumerate(expected_values):
        assert torch.all(reordered["image"][i] == expected)


def test_reorder_channels_rejects_mismatched_modality_sets():
    data = {"image": torch.zeros(4, 2, 2, 2)}
    try:
        reorder_channels(data, MSD_BRAIN_MODALITY_ORDER, ["FLAIR", "T1w"])
        assert False, "expected ValueError for mismatched modality sets"
    except ValueError:
        pass


def test_label_conversion_produces_three_nested_regions():
    # raw MSD labels: 0=background, 1=edema, 2=non-enhancing, 3=enhancing
    label = np.zeros((4, 4, 4))
    label[0, 0, 0] = 1  # edema
    label[1, 1, 1] = 2  # non-enhancing tumor
    label[2, 2, 2] = 3  # enhancing tumor

    converted = convert_msd_brain_label_to_tc_wt_et(label)

    assert converted.shape == (3, 4, 4, 4)
    # the enhancing-tumor voxel appears as positive in all three nested regions
    assert converted[0, 2, 2, 2] == 1  # TC includes ET
    assert converted[1, 2, 2, 2] == 1  # WT includes everything
    assert converted[2, 2, 2, 2] == 1  # ET itself
    # the non-enhancing voxel is in TC and WT but not ET
    assert converted[0, 1, 1, 1] == 1
    assert converted[1, 1, 1, 1] == 1
    assert converted[2, 1, 1, 1] == 0
    # the edema-only voxel is in WT only
    assert converted[0, 0, 0, 0] == 0
    assert converted[1, 0, 0, 0] == 1
    assert converted[2, 0, 0, 0] == 0


def test_convert_msd_brain_labeld_handles_leading_channel_dim():
    label = np.zeros((1, 2, 2, 2))
    label[0, 0, 0, 0] = 3
    transform = ConvertMSDBrainLabeld(keys=("label",))
    result = transform({"label": label, "other": "untouched"})
    assert result["label"].shape == (3, 2, 2, 2)
    assert result["other"] == "untouched"
