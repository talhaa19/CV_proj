"""Correctness tests for the Pretreat-MetsToBrain-Masks preprocessing
pipeline. Label-conversion test is synthetic/fast. The real-data pipeline
smoke test is skipped automatically if the real dataset isn't present in
this checkout (same convention as the MSD track's own real-data tests)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oncoscope.preprocessing.adamm_transforms import (
    PRETREAT_MODALITY_ORDER,
    build_adamm_deterministic_validation_transforms,
    build_adamm_training_transforms,
    convert_pretreat_label_to_onehot,
    patient_files,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
_requires_real_data = pytest.mark.skipif(not DATASET_ROOT.exists(), reason="real Pretreat-MetsToBrain-Masks dataset not present in this checkout")


def test_convert_pretreat_label_to_onehot_splits_each_raw_label_to_its_own_channel():
    raw = np.array([
        [[0, 1, 2], [3, 0, 1]],
        [[2, 3, 0], [1, 2, 3]],
    ])  # arbitrary small volume with every label value present
    onehot = convert_pretreat_label_to_onehot(raw)
    assert onehot.shape == (3, 2, 2, 3)
    for i, raw_value in enumerate((1, 2, 3)):
        assert np.array_equal(onehot[i], (raw == raw_value).astype(np.float32))
    # every voxel belongs to at most one foreground channel (labels are disjoint by construction)
    assert np.all(onehot.sum(axis=0) <= 1.0)


def test_convert_pretreat_label_to_onehot_handles_channel_first_input():
    raw_3d = np.zeros((2, 2, 2))
    raw_3d[0, 0, 0] = 1
    raw_4d = raw_3d[None]  # (1, 2, 2, 2), as EnsureChannelFirstd would produce
    onehot_from_3d = convert_pretreat_label_to_onehot(raw_3d)
    onehot_from_4d = convert_pretreat_label_to_onehot(raw_4d)
    assert np.array_equal(onehot_from_3d, onehot_from_4d)


@_requires_real_data
def test_real_patient_loads_through_the_full_training_pipeline():
    """Genuine end-to-end smoke test: real NIfTI files for one real patient,
    through the actual Compose pipeline used for training."""
    patient_id = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())[0]
    files = patient_files(DATASET_ROOT / patient_id, patient_id)
    transform = build_adamm_training_transforms(patch_size=32)
    out = transform(files)
    sample = out[0] if isinstance(out, list) else out
    assert sample["image"].shape == (4, 32, 32, 32)
    assert sample["label"].shape == (3, 32, 32, 32)
    assert np.isfinite(np.asarray(sample["image"])).all()


@_requires_real_data
def test_real_patient_deterministic_validation_transform_is_actually_deterministic():
    patient_id = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())[0]
    files = patient_files(DATASET_ROOT / patient_id, patient_id)
    transform = build_adamm_deterministic_validation_transforms(patch_size=32)
    out1 = transform(files)
    out2 = transform(files)
    np.testing.assert_array_equal(np.asarray(out1["image"]), np.asarray(out2["image"]))
