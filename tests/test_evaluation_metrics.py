"""Regression tests for oncoscope.evaluation.metrics' HD95 physical-units
fix (2026-12-05, independent audit, item 9, confirmed real bug):
hausdorff95_per_channel never passed `spacing` to MONAI's
HausdorffDistanceMetric, so the result was always a voxel-grid distance
(every axis treated as spacing 1.0) even though every caller's field was
labeled "_hd95_mm". For isotropic 1mm data the two happen to coincide
numerically, which is why this went unnoticed -- the bug only shows up
under genuinely anisotropic spacing, which is what this file tests."""
from __future__ import annotations

import numpy as np
import torch

from oncoscope.evaluation.metrics import hausdorff95_per_channel, per_region_voxel_metrics


def _single_voxel_pair(offset: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """pred has one foreground voxel at the origin; target has one
    foreground voxel `offset` away -- isolates HD95 to a single, exactly
    known point-to-point distance."""
    shape = (1, 1, 8, 8, 8)
    pred = torch.zeros(shape)
    target = torch.zeros(shape)
    pred[0, 0, 0, 0, 0] = 1.0
    target[0, 0, offset[0], offset[1], offset[2]] = 1.0
    return pred, target


def test_hd95_under_anisotropic_spacing_differs_from_voxel_grid_distance():
    pred, target = _single_voxel_pair(offset=(0, 0, 4))  # 4 voxels along the z axis only
    voxel_grid_distance = hausdorff95_per_channel(pred, target, spacing=None)
    physical_distance = hausdorff95_per_channel(pred, target, spacing=(1.0, 1.0, 5.0))  # z-axis is 5mm/voxel

    assert float(voxel_grid_distance[0, 0]) == 4.0
    # 4 voxels at 5mm/voxel along z = 20mm -- genuinely different from the voxel-grid number,
    # proving spacing is actually applied, not silently ignored.
    assert float(physical_distance[0, 0]) == 20.0
    assert float(physical_distance[0, 0]) != float(voxel_grid_distance[0, 0])


def test_hd95_isotropic_spacing_matches_voxel_grid_distance():
    """Sanity check for why the bug went unnoticed: at spacing=(1,1,1), the
    physical-distance and voxel-grid codepaths must agree exactly."""
    pred, target = _single_voxel_pair(offset=(3, 0, 0))
    voxel_grid_distance = hausdorff95_per_channel(pred, target, spacing=None)
    physical_distance = hausdorff95_per_channel(pred, target, spacing=(1.0, 1.0, 1.0))
    assert float(physical_distance[0, 0]) == float(voxel_grid_distance[0, 0]) == 3.0


def test_per_region_voxel_metrics_key_name_reflects_whether_real_spacing_was_used():
    shape = (3, 4, 4, 4)
    pred = np.zeros(shape, dtype=np.float32)
    gt = np.zeros(shape, dtype=np.float32)
    pred[0, 0, 0, 0] = 1.0
    gt[0, 0, 0, 0] = 1.0

    out_no_spacing = per_region_voxel_metrics(pred, gt, voxel_volume_mm3=1.0, spacing=None)
    assert "TC_hd95_vox" in out_no_spacing
    assert "TC_hd95_mm" not in out_no_spacing

    out_with_spacing = per_region_voxel_metrics(pred, gt, voxel_volume_mm3=1.0, spacing=(1.0, 1.0, 2.0))
    assert "TC_hd95_mm" in out_with_spacing
    assert "TC_hd95_vox" not in out_with_spacing


def test_per_region_voxel_metrics_anisotropic_spacing_changes_the_hd95_value():
    """The field the directive explicitly asked for: a regression test under genuinely
    anisotropic (non-cubic-voxel) spacing, not just isotropic data where the bug is invisible."""
    shape = (3, 6, 6, 6)
    pred = np.zeros(shape, dtype=np.float32)
    gt = np.zeros(shape, dtype=np.float32)
    pred[0, 0, 0, 0] = 1.0
    gt[0, 0, 0, 3] = 1.0  # 3 voxels away along the last axis only

    out_vox = per_region_voxel_metrics(pred, gt, voxel_volume_mm3=1.0, spacing=None)
    out_mm = per_region_voxel_metrics(pred, gt, voxel_volume_mm3=1.0, spacing=(1.0, 1.0, 4.0))

    assert out_vox["TC_hd95_vox"] == 3.0
    assert out_mm["TC_hd95_mm"] == 12.0  # 3 voxels * 4mm/voxel
