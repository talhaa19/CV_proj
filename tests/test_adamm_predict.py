"""Correctness tests for the AdaMM inference adapter
(oncoscope.inference.adamm_predict). Uses a freshly-initialized (untrained)
student saved to a temp checkpoint to prove the LOADING/INFERENCE MECHANISM
works correctly end to end on real patient files -- this is explicitly a
mechanism test, never a claim about trained-model output quality (no real
AdaMM checkpoint exists yet during this cycle's development; the real
checkpoint registration/evaluation happens once training produces one, see
scripts/run_adamm_evaluation.py)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

import numpy as np

from oncoscope.inference.adamm_predict import (
    AdaMMCheckpointRegistry,
    _decode_mutually_exclusive_masks,
    _global_context_view,
    run_adamm_inference,
)
from oncoscope.models.adamm.backbone import N_MODALITIES
from oncoscope.models.adamm.lgrm import N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
_requires_real_data = pytest.mark.skipif(not DATASET_ROOT.exists(), reason="real Pretreat-MetsToBrain-Masks dataset not present in this checkout")


def _save_untrained_checkpoint(tmp_path, model_config) -> Path:
    student = AdaMMStudent(model_config)
    path = tmp_path / "untrained_student.pt"
    torch.save(student.state_dict(), path)
    return path


def test_global_context_view_is_not_biased_toward_the_first_corner():
    """Real bug fixed (2026-12-05, independent audit, item 7): the previous "center crop" was
    actually tensor[:, :, :roi, :roi, :roi] -- the volume's first CORNER, not its center or any
    representative sample. Proves the fix is no longer corner-biased: a strong signal placed only
    in the far corner (opposite the one the old slice took) must still show up in the global
    context view, which the old corner-slice would have missed entirely (it would see all zeros)."""
    roi_size = (8, 8, 8)
    tensor = torch.zeros(1, 1, 32, 32, 32)
    tensor[:, :, -4:, -4:, -4:] = 1.0  # signal only in the far corner, opposite index [0,0,0]

    old_corner_slice = tensor[:, :, : roi_size[0], : roi_size[1], : roi_size[2]]
    assert old_corner_slice.sum().item() == 0.0, "sanity check: the old corner-crop bug would see nothing here"

    view = _global_context_view(tensor, roi_size)
    assert view.shape[2:] == roi_size
    assert view.sum().item() > 0.0, "the far-corner signal must survive into the global context view"


def test_global_context_view_passes_through_when_already_small_enough():
    roi_size = (16, 16, 16)
    tensor = torch.randn(1, 1, 8, 8, 8)
    view = _global_context_view(tensor, roi_size)
    assert torch.equal(view, tensor)


def test_decode_mutually_exclusive_masks_produces_no_overlap():
    """Real bug fixed (2026-12-05, independent audit, item 8): NET/ED/ET are largely disjoint
    anatomical regions (see lgrm.py's own HONEST NOTE), but independent per-channel sigmoid
    thresholding at 0.5 can mark the same voxel active in more than one channel. Constructs
    overlapping high-probability channels on purpose and confirms the decoded output never has
    more than one active channel at any voxel."""
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.4, 0.9, size=(3, 4, 4, 4)).astype(np.float32)  # deliberately overlap-prone
    binary = _decode_mutually_exclusive_masks(probs, threshold=0.5)
    assert binary.shape == probs.shape
    assert (binary.sum(axis=0) <= 1).all(), "no voxel may be active in more than one of NET/ED/ET"


def test_decode_mutually_exclusive_masks_background_stays_all_zero():
    probs = np.full((3, 2, 2, 2), 0.2, dtype=np.float32)  # every channel below threshold everywhere
    binary = _decode_mutually_exclusive_masks(probs, threshold=0.5)
    assert binary.sum() == 0, "a voxel where no channel clears the threshold must be background in all channels"


def test_decode_mutually_exclusive_masks_picks_the_highest_probability_channel():
    probs = np.zeros((3, 1, 1, 1), dtype=np.float32)
    probs[0] = 0.6
    probs[1] = 0.9  # ET-like channel is the clear winner at this voxel
    probs[2] = 0.7
    binary = _decode_mutually_exclusive_masks(probs, threshold=0.5)
    assert binary[:, 0, 0, 0].tolist() == [0, 1, 0]


@_requires_real_data
def test_real_inference_mechanism_complete_modalities(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    checkpoint_path = _save_untrained_checkpoint(tmp_path, model_config)
    AdaMMCheckpointRegistry.clear()

    patient_id = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())[0]
    patient_dir = DATASET_ROOT / patient_id
    modality_paths = {
        "T1": patient_dir / f"{patient_id}-t1n.nii.gz",
        "T1Gd": patient_dir / f"{patient_id}-t1c.nii.gz",
        "T2": patient_dir / f"{patient_id}-t2w.nii.gz",
        "FLAIR": patient_dir / f"{patient_id}-t2f.nii.gz",
    }

    result = run_adamm_inference(checkpoint_path, modality_paths, model_config=model_config, roi_size=(32, 32, 32))
    assert result.missing_modalities == []
    assert result.present_modalities == ["T1", "T1Gd", "T2", "FLAIR"]
    assert result.probabilities.shape == (3, *result.original_shape)
    assert result.binary_masks.shape == result.probabilities.shape
    assert result.presence_probabilities is None  # no lesion_checkpoint_path given
    assert result.latency_seconds > 0


@_requires_real_data
def test_real_inference_mechanism_missing_modality_zero_fills(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    checkpoint_path = _save_untrained_checkpoint(tmp_path, model_config)
    AdaMMCheckpointRegistry.clear()

    patient_id = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())[0]
    patient_dir = DATASET_ROOT / patient_id
    modality_paths = {
        "T1": patient_dir / f"{patient_id}-t1n.nii.gz",
        "T1Gd": patient_dir / f"{patient_id}-t1c.nii.gz",
        "T2": patient_dir / f"{patient_id}-t2w.nii.gz",
        # FLAIR deliberately omitted
    }

    result = run_adamm_inference(checkpoint_path, modality_paths, model_config=model_config, roi_size=(32, 32, 32))
    assert result.missing_modalities == ["FLAIR"]
    assert result.present_modalities == ["T1", "T1Gd", "T2"]
    assert result.probabilities.shape == (3, *result.original_shape)


@_requires_real_data
def test_real_inference_rejects_incompatible_checkpoint(tmp_path):
    """A checkpoint built with a different base_channels (hence different
    layer shapes) must fail loudly, not silently truncate-load."""
    small_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    checkpoint_path = _save_untrained_checkpoint(tmp_path, small_config)
    AdaMMCheckpointRegistry.clear()

    patient_id = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())[0]
    patient_dir = DATASET_ROOT / patient_id
    modality_paths = {
        "T1": patient_dir / f"{patient_id}-t1n.nii.gz",
        "T1Gd": patient_dir / f"{patient_id}-t1c.nii.gz",
        "T2": patient_dir / f"{patient_id}-t2w.nii.gz",
        "FLAIR": patient_dir / f"{patient_id}-t2f.nii.gz",
    }
    wrong_config = AdaMMConfig(base_channels=8, n_graph_nodes=4, out_channels=N_LESION_TYPES)  # mismatched base_channels
    with pytest.raises(RuntimeError, match="mismatch"):
        run_adamm_inference(checkpoint_path, modality_paths, model_config=wrong_config, roi_size=(32, 32, 32))
