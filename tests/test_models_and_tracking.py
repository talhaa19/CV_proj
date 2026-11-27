"""Smoke tests for model construction, metrics, and the experiment registry.
No training, no real data -- structural/behavioral checks only.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from oncoscope.evaluation import metrics
from oncoscope.experiment_tracking.registry import ExperimentRow, append_rows
from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
from oncoscope.models.baseline.segresnet_vae_faithful import build_faithful_segresnet_vae


def test_reference_and_faithful_models_differ():
    reference = build_reference_segresnet()
    faithful = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    ref_params = sum(p.numel() for p in reference.parameters())
    faithful_params = sum(p.numel() for p in faithful.parameters())
    # The VAE branch adds parameters -- if these were equal, the two classes
    # would be interchangeable, which is exactly the mistake this repo exists
    # to avoid (see docs/research/myronenko_2018_segresnet_vae.md).
    assert faithful_params > ref_params


def test_false_positive_volume_metric():
    pred = torch.tensor([[[[1, 0], [1, 0]]]])
    target = torch.tensor([[[[0, 0], [1, 0]]]])
    fpv = metrics.false_positive_volume(pred, target, voxel_volume_mm3=2.0)
    assert fpv == 2.0  # exactly one false-positive voxel * 2mm^3


def test_experiment_registry_appends_row():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "registry.csv"
        row = ExperimentRow(
            run_id="smoke-test", config_path="configs/baseline_segresnet.yaml",
            manifest_sha256="deadbeef", git_commit="unknown",
            model_name="segresnet_reference", split="val",
            metric_name="dice", metric_value=0.0,
        )
        append_rows([row], path=path)
        assert path.exists()
        assert "smoke-test" in path.read_text()
