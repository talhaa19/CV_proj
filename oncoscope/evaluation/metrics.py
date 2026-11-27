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
