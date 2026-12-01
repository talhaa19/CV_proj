"""Verifies the acquired MONAI brats_mri_segmentation checkpoint loads strictly
into this project's plain SegResNet reference model -- no silently ignored
parameters. See docs/research/checkpoint_acquisition_m2b.md.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet

CHECKPOINT = Path(__file__).resolve().parents[1] / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
EXPECTED_SHA256 = "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae"

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoint not downloaded")


def test_checkpoint_hash_matches_recorded_provenance():
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256


def test_checkpoint_loads_strictly_no_missing_or_unexpected_keys():
    model = build_reference_segresnet()
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state_dict, strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []
