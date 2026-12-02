"""Tests for channel reordering and label conversion -- the two places a
silent modality/label mismatch could corrupt training without raising an
error (see docs/research/myronenko_2018_segresnet_vae.md).
"""
from __future__ import annotations

import numpy as np
import torch

from pathlib import Path

import pytest

from oncoscope.preprocessing.transforms import (
    MONAI_BUNDLE_MODALITY_ORDER,
    MSD_BRAIN_MODALITY_ORDER,
    ConvertMSDBrainLabeld,
    ReorderChannelsd,
    build_deterministic_validation_transforms,
    build_distillation_training_transforms,
    convert_msd_brain_label_to_tc_wt_et,
    reorder_channels,
)

_REAL_PATIENT_IMAGE = Path("data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz")
_REAL_PATIENT_LABEL = Path("data/raw/msd_task01/Task01_BrainTumour/labelsTr/BRATS_004.nii.gz")
_requires_real_data = pytest.mark.skipif(
    not (_REAL_PATIENT_IMAGE.exists() and _REAL_PATIENT_LABEL.exists()),
    reason="real MSD dataset not present in this checkout",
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


def test_reorder_channelsd_dict_wrapper_matches_plain_function():
    image = torch.stack([torch.full((2, 2, 2), float(i)) for i in range(4)])
    out = ReorderChannelsd(MSD_BRAIN_MODALITY_ORDER, MONAI_BUNDLE_MODALITY_ORDER)({"image": image, "other": "kept"})
    expected = reorder_channels({"image": image}, MSD_BRAIN_MODALITY_ORDER, MONAI_BUNDLE_MODALITY_ORDER)["image"]
    assert torch.equal(out["image"], expected)
    assert out["other"] == "kept"


@_requires_real_data
def test_training_pipeline_prefix_reorders_channels_before_patch_sampling():
    """Regression test for a real bug caught while wiring the M2-C
    distillation notebook: standard_preprocessing() alone leaves channels
    in MSD's native FLAIR/T1w/T1gd/T2w order, but the pretrained checkpoint
    (and therefore the distillation teacher, which loads that checkpoint)
    expects T1gd/T1w/T2w/FLAIR -- training against the un-reordered order
    would silently feed every channel to the wrong input slot. Checks the
    LoadImaged -> EnsureChannelFirstd -> ReorderChannelsd prefix (the part
    that actually moves data between channels) against the same raw file
    read directly with nibabel and reordered with the already-verified
    plain `reorder_channels` function -- exact voxel-for-voxel equality,
    since no resampling/cropping has happened yet at this point in the
    pipeline."""
    import nibabel as nib
    import numpy as np
    from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged

    prefix = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"], channel_dim=-1),
        ReorderChannelsd(MSD_BRAIN_MODALITY_ORDER, MONAI_BUNDLE_MODALITY_ORDER),
    ])
    out = prefix({"image": str(_REAL_PATIENT_IMAGE)})
    pipeline_image = np.asarray(out["image"])

    raw = np.asarray(nib.load(str(_REAL_PATIENT_IMAGE)).dataobj, dtype=np.float32)  # (H, W, D, 4), MSD order
    for bundle_i, modality in enumerate(MONAI_BUNDLE_MODALITY_ORDER):
        msd_i = MSD_BRAIN_MODALITY_ORDER.index(modality)
        assert np.allclose(pipeline_image[bundle_i], raw[..., msd_i]), f"channel {bundle_i} ({modality}) does not match raw MSD channel {msd_i}"


@_requires_real_data
def test_deterministic_validation_transform_is_actually_deterministic_unlike_training_crop():
    """Audit-correction (M2-C, confirmed finding #7): the previous
    validation-during-training loader reused build_distillation_training_
    transforms directly, whose RandCropByPosNegLabeld crop is a fresh
    random draw every call -- per-epoch validation Dice partly reflected
    "did this epoch's random crop happen to be easy," not a stable signal.
    build_deterministic_validation_transforms must return the exact same
    crop on repeated calls against the same file; the training transform,
    by contrast, is expected to vary."""
    det = build_deterministic_validation_transforms(patch_size=32)
    files = {"image": str(_REAL_PATIENT_IMAGE), "label": str(_REAL_PATIENT_LABEL)}
    out1 = det(dict(files))
    out2 = det(dict(files))
    assert np.allclose(np.asarray(out1["image"]), np.asarray(out2["image"])), "deterministic validation transform produced two different crops"
    assert out1["image"].shape == (4, 32, 32, 32)

    rand = build_distillation_training_transforms(patch_size=32)
    rand_out1 = rand(dict(files))[0]  # RandCropByPosNegLabeld returns a list even with num_samples=1
    rand_out2 = rand(dict(files))[0]
    assert not np.allclose(np.asarray(rand_out1["image"]), np.asarray(rand_out2["image"])), (
        "sanity check failed: the training transform's random crop returned the same patch twice "
        "in a row, which would make this an invalid baseline for the determinism claim above"
    )
