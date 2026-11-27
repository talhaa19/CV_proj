"""Evaluation metrics -- thin wrappers around MONAI's metric implementations
so every part of the project computes Dice/surface-distance the same way.
"""
from __future__ import annotations

import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric


def dice_per_channel(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    metric = DiceMetric(include_background=True, reduction="none")
    return metric(pred, target)


def hausdorff95_per_channel(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")
    return metric(pred, target)


def false_positive_volume(pred: torch.Tensor, target: torch.Tensor, voxel_volume_mm3: float) -> float:
    """Volume of predicted-positive voxels with no overlapping ground truth --
    the metric the autoPET challenge itself reports (docs/research/autopet_2024.md)."""
    fp_voxels = ((pred > 0) & (target == 0)).sum().item()
    return fp_voxels * voxel_volume_mm3


def safe_mean(values: torch.Tensor) -> float:
    """Mean that excludes undefined empty-mask results. Verified empirically
    (tests/test_training_quality_assurance.py) that MONAI's metrics encode
    "undefined" two different ways depending on the case: NaN when BOTH
    prediction and ground truth are empty (DiceMetric, HausdorffDistanceMetric),
    and +inf when only one side is empty (HausdorffDistanceMetric). Filtering
    only NaN silently lets an inf poison the mean -- both must be excluded."""
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return float("nan")
    return float(finite.mean())
