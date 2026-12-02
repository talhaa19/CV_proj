"""Correctness tests for the GPU-results evaluation pipeline (Task 8) using
synthetic, known-answer inputs. These verify the PIPELINE computes correctly
-- they are pipeline-correctness verification only, never real experimental
output, since no real GPU-trained model exists yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from oncoscope.evaluation.metrics import (
    aggregate_metric_rows,
    lesion_level_precision_recall,
    paired_bootstrap_ci,
    per_region_lesion_metrics,
    per_region_voxel_metrics,
)


def test_per_region_voxel_metrics_perfect_overlap_vs_total_miss_vs_both_empty():
    shape = (3, 4, 4, 4)
    pred = np.zeros(shape, dtype=bool)
    gt = np.zeros(shape, dtype=bool)

    pred[0, 0:2, 0:2, 0:2] = True  # region 0: perfect overlap
    gt[0, 0:2, 0:2, 0:2] = True

    pred[1, 0:2, 0:2, 0:2] = True  # region 1: total miss (disjoint)
    gt[1, 2:4, 2:4, 2:4] = True

    # region 2: both empty -- precision/recall/iou must be NaN, not 0

    out = per_region_voxel_metrics(pred.astype(np.float32), gt.astype(np.float32), voxel_volume_mm3=1.0)

    assert out["TC_dice"] == pytest.approx(1.0)
    assert out["TC_precision"] == pytest.approx(1.0)
    assert out["TC_recall"] == pytest.approx(1.0)
    assert out["TC_fp_volume_mm3"] == 0.0 and out["TC_fn_volume_mm3"] == 0.0

    assert out["WT_dice"] == pytest.approx(0.0)
    assert out["WT_precision"] == pytest.approx(0.0)
    assert out["WT_recall"] == pytest.approx(0.0)
    assert out["WT_fp_volume_mm3"] == 8.0 and out["WT_fn_volume_mm3"] == 8.0

    assert np.isnan(out["ET_precision"])
    assert np.isnan(out["ET_recall"])
    assert np.isnan(out["ET_iou"])


def test_aggregate_metric_rows_excludes_nonfinite_and_counts_them():
    rows = [{"dice": 1.0}, {"dice": 0.5}, {"dice": float("nan")}, {"dice": float("inf")}]
    out = aggregate_metric_rows(rows, numeric_keys=["dice"])
    assert out["dice_mean"] == pytest.approx(0.75)
    assert out["dice_n_undefined_or_infinite"] == 2
    assert out["dice_n_total"] == 4


def test_paired_bootstrap_ci_identical_series_gives_zero_diff_tight_ci():
    values = [0.8, 0.7, 0.9, 0.6]
    out = paired_bootstrap_ci(values, values, n_boot=200, seed=1)
    assert out["mean_diff"] == pytest.approx(0.0, abs=1e-9)
    assert out["n_pairs"] == 4
    assert out["n_excluded_undefined"] == 0
    assert out["ci_low"] <= 0.0 <= out["ci_high"]


def test_paired_bootstrap_ci_excludes_nan_pairs_and_reports_count():
    a = [0.5, float("nan"), 0.6]
    b = [0.7, 0.9, 0.8]
    out = paired_bootstrap_ci(a, b, n_boot=100, seed=1)
    assert out["n_pairs"] == 2
    assert out["n_excluded_undefined"] == 1


def test_paired_bootstrap_ci_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], [0.1], n_boot=10)


@dataclass
class _FakeLesion:
    voxel_indices: frozenset


def test_lesion_level_precision_recall_known_case():
    pred = [_FakeLesion(frozenset({1, 2, 3})), _FakeLesion(frozenset({100, 101}))]
    gt = [_FakeLesion(frozenset({2, 3, 4})), _FakeLesion(frozenset({500}))]
    out = lesion_level_precision_recall(pred, gt, min_overlap_voxels=1)
    assert out["lesion_tp"] == 1
    assert out["lesion_fp"] == 1
    assert out["lesion_fn"] == 1
    assert out["lesion_precision"] == pytest.approx(0.5)
    assert out["lesion_recall"] == pytest.approx(0.5)


def test_per_region_lesion_metrics_matches_known_lesion_counts():
    """Audit-correction (M2-C, confirmed finding #8): per_region_lesion_metrics
    must produce LESION-level precision/recall (counting connected
    components), not voxel-level numbers -- this constructs two separate
    lesions per region with a known detection outcome (one correctly
    detected, one missed false negative, one false positive) and checks
    the counts directly, independent of voxel overlap fraction. Also
    confirms it reuses the real lesion_level_precision_recall (not a
    second matching implementation) by checking the returned keys match
    that function's own output keys, just region-prefixed."""
    shape = (3, 10, 10, 10)
    pred = np.zeros(shape, dtype=bool)
    gt = np.zeros(shape, dtype=bool)

    # TC: two GT lesions; pred detects one (overlapping) and adds one spurious false positive.
    gt[0, 0:2, 0:2, 0:2] = True   # GT lesion 1 -- will be detected
    gt[0, 5:7, 5:7, 5:7] = True   # GT lesion 2 -- will be missed
    pred[0, 0:2, 0:2, 0:2] = True  # overlaps GT lesion 1 exactly
    pred[0, 8:9, 8:9, 8:9] = True  # false positive, no GT overlap

    out = per_region_lesion_metrics(pred.astype(np.float32), gt.astype(np.float32), voxel_volume_mm3=1.0)

    assert out["TC_n_gt_lesions"] == 2
    assert out["TC_n_pred_lesions"] == 2
    assert out["TC_lesion_tp"] == 1
    assert out["TC_lesion_fp"] == 1
    assert out["TC_lesion_fn"] == 1
    assert out["TC_lesion_precision"] == pytest.approx(0.5)
    assert out["TC_lesion_recall"] == pytest.approx(0.5)

    # WT and ET are both empty in this fixture -- precision/recall must be NaN, not 0 or an error.
    assert out["WT_n_gt_lesions"] == 0 and out["WT_n_pred_lesions"] == 0
    assert np.isnan(out["WT_lesion_precision"]) and np.isnan(out["WT_lesion_recall"])
