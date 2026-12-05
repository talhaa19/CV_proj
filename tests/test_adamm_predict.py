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

from oncoscope.inference.adamm_predict import AdaMMCheckpointRegistry, run_adamm_inference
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
