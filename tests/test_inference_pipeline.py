"""Real CPU inference smoke test using the acquired checkpoint and a real
val-split patient. Skipped automatically if the checkpoint or raw data
weren't acquired in this environment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oncoscope.inference.predict import (
    CheckpointRegistry,
    detect_missing_modalities,
    run_inference,
    save_segmentation_nifti,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
VAL_PATIENT_IMAGE = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr" / "BRATS_004.nii.gz"

pytestmark = pytest.mark.skipif(
    not CHECKPOINT.exists() or not VAL_PATIENT_IMAGE.exists(),
    reason="checkpoint or raw MSD data not present in this environment",
)


def test_detect_missing_modalities_all_present():
    channels = {"FLAIR": np.zeros((2, 2, 2)), "T1w": np.zeros((2, 2, 2)), "T1gd": np.zeros((2, 2, 2)), "T2w": np.zeros((2, 2, 2))}
    assert detect_missing_modalities(channels) == []


def test_detect_missing_modalities_reports_missing():
    channels = {"FLAIR": np.zeros((2, 2, 2))}
    assert set(detect_missing_modalities(channels)) == {"T1w", "T1gd", "T2w"}


def test_real_inference_on_val_patient_BRATS_004(tmp_path):
    CheckpointRegistry.clear()
    result = run_inference(checkpoint_path=CHECKPOINT, image_path=VAL_PATIENT_IMAGE)

    assert result.missing_modalities == []
    assert result.probabilities.shape == (3,) + result.original_shape
    assert 0.0 <= result.probabilities.min() <= result.probabilities.max() <= 1.0
    assert result.latency_seconds > 0
    assert result.device == "cpu"

    out = save_segmentation_nifti(result, tmp_path / "pred_wt.nii.gz", channel=1)
    assert out.exists()


def test_missing_modality_fill_produces_valid_output(tmp_path):
    """Dropping T1gd should still run (zero-filled) and not crash, with the
    missing modality reported explicitly -- not silently inferred."""
    CheckpointRegistry.clear()
    import nibabel as nib

    img = nib.load(str(VAL_PATIENT_IMAGE))
    data = np.asarray(img.dataobj, dtype=np.float32)
    modality_paths = {}
    for i, name in enumerate(["FLAIR", "T1w", "T2w"]):  # deliberately omit T1gd
        p = tmp_path / f"{name}.nii.gz"
        idx = ["FLAIR", "T1w", "T1gd", "T2w"].index(name)
        nib.save(nib.Nifti1Image(data[..., idx], img.affine), str(p))
        modality_paths[name] = p

    result = run_inference(checkpoint_path=CHECKPOINT, modality_paths=modality_paths)
    assert result.missing_modalities == ["T1gd"]
    assert result.probabilities.shape[0] == 3


def test_run_inference_accepts_a_preloaded_model_for_evaluating_trained_students():
    """The M2-C GPU notebook evaluates trained distillation students (in-memory
    nn.Module, not a checkpoint path on disk) through this same sliding-window
    pipeline -- added for that, exercised here against the baseline
    architecture itself (same net, loaded a different way) to prove the
    `model=` path produces the same result as the `checkpoint_path=` path."""
    CheckpointRegistry.clear()
    via_checkpoint = run_inference(checkpoint_path=CHECKPOINT, image_path=VAL_PATIENT_IMAGE)

    from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
    import torch

    net = build_reference_segresnet()
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    via_model = run_inference(model=net, image_path=VAL_PATIENT_IMAGE)

    assert np.allclose(via_checkpoint.probabilities, via_model.probabilities)


def test_run_inference_rejects_both_or_neither_of_checkpoint_path_and_model():
    import pytest as _pytest

    with _pytest.raises(ValueError):
        run_inference(image_path=VAL_PATIENT_IMAGE)  # neither given
    with _pytest.raises(ValueError):
        from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
        run_inference(checkpoint_path=CHECKPOINT, model=build_reference_segresnet(), image_path=VAL_PATIENT_IMAGE)  # both given
