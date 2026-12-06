"""Evaluation metrics -- thin wrappers around MONAI's metric implementations
so every part of the project computes Dice/surface-distance the same way.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric


def dice_per_channel(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    metric = DiceMetric(include_background=True, reduction="none")
    return metric(pred, target)


def hausdorff95_per_channel(pred: torch.Tensor, target: torch.Tensor, spacing: tuple[float, float, float] | None = None) -> torch.Tensor:
    """Real bug found and fixed (2026-12-05, independent audit, confirmed):
    this never passed `spacing` to MONAI's HausdorffDistanceMetric, so the
    result was always a VOXEL-GRID distance (treats each axis as spacing
    1.0), not physical millimeters -- yet every caller labeled the output
    field "_hd95_mm". For 1mm-isotropic data the two happen to coincide
    numerically, but nothing enforced that, and this dataset's real
    per-patient spacing was never actually checked at this call site.
    `spacing=None` preserves the old (voxel-grid) behavior for existing
    callers that haven't been audited/fixed yet (scripts/run_m2b_robustness_experiments.py,
    out of this directive's AdaMM-only scope); callers that pass real
    per-axis mm spacing get a genuinely correct physical-distance result."""
    metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")
    if spacing is not None:
        return metric(pred, target, spacing=[spacing] * pred.shape[0])
    return metric(pred, target)


def false_positive_volume(pred: torch.Tensor, target: torch.Tensor, voxel_volume_mm3: float) -> float:
    """Volume of predicted-positive voxels with no overlapping ground truth --
    the metric the autoPET challenge itself reports (docs/research/autopet_2024.md)."""
    fp_voxels = ((pred > 0) & (target == 0)).sum().item()
    return fp_voxels * voxel_volume_mm3


def safe_mean(values: torch.Tensor) -> float:
    """Mean that excludes undefined empty-mask results. Verified empirically
    (tests/test_training_quality_assurance.py) that MONAI's metrics encode
    "undefined" two different ways depending on the case: NaN when the ground
    truth is empty (DiceMetric, whatever the prediction holds; checked
    2026-12-06) or when both sides are empty (HausdorffDistanceMetric), and
    +inf when only one side is empty (HausdorffDistanceMetric). Filtering
    only NaN silently lets an inf poison the mean -- both must be excluded."""
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return float("nan")
    return float(finite.mean())


def per_region_lesion_metrics(
    binary_masks: np.ndarray, gt_multichannel: np.ndarray, voxel_volume_mm3: float, regions: tuple[str, ...] = ("TC", "WT", "ET")
) -> dict:
    """Audit-correction (M2-C, confirmed finding #8): per-region lesion-
    LEVEL precision/recall for the GPU-results evaluation pipeline,
    distinct from per_region_voxel_metrics' voxel-level numbers. Reuses
    the existing, already-tested `lesion_level_precision_recall` (one-to-
    one matching, >= min_overlap_voxels shared voxels) rather than a
    second lesion-matching implementation -- this function only adapts
    oncoscope.evaluation.tumor_analytics.connected_components' output
    (centroid/bbox/voxel_count, no flat voxel-index set) into the
    `.voxel_indices`-bearing objects that function expects."""
    from dataclasses import dataclass

    from scipy import ndimage

    from oncoscope.evaluation.tumor_analytics import connected_components

    @dataclass
    class _IndexedLesion:
        voxel_indices: frozenset

    out: dict = {}
    for i, region in enumerate(regions):
        pred_mask = binary_masks[i] > 0
        gt_mask = gt_multichannel[i] > 0
        pred_labeled, _ = ndimage.label(pred_mask)
        gt_labeled, _ = ndimage.label(gt_mask)
        pred_lesions = connected_components(pred_mask, voxel_volume_mm3)
        gt_lesions = connected_components(gt_mask, voxel_volume_mm3)
        pred_indexed = [_IndexedLesion(frozenset(np.flatnonzero(pred_labeled.ravel() == lesion.component_index))) for lesion in pred_lesions]
        gt_indexed = [_IndexedLesion(frozenset(np.flatnonzero(gt_labeled.ravel() == lesion.component_index))) for lesion in gt_lesions]

        result = lesion_level_precision_recall(pred_indexed, gt_indexed)
        out.update({f"{region}_{k}": v for k, v in result.items()})
        out[f"{region}_n_pred_lesions"] = len(pred_lesions)
        out[f"{region}_n_gt_lesions"] = len(gt_lesions)
    return out


def per_region_voxel_metrics(
    binary_masks: np.ndarray, gt_multichannel: np.ndarray, voxel_volume_mm3: float, regions: tuple[str, ...] = ("TC", "WT", "ET"),
    spacing: tuple[float, float, float] | None = None,
) -> dict:
    """Generalizes the per-region (Dice, HD95, IoU, precision, recall, FP/FN
    volume) computation first written inline in
    scripts/run_m2b_robustness_experiments.py so the GPU-results pipeline
    (Task 8) computes every metric the same way the already-verified M2-B
    robustness numbers were computed, rather than a second, possibly
    diverging implementation. binary_masks/gt_multichannel: (len(regions), ...)
    boolean-like arrays, channel order matching `regions`.

    `spacing`: optional real per-axis (x, y, z) mm spacing. When given,
    HD95 is a genuine physical distance and reported as "{region}_hd95_mm".
    When omitted (default, preserving the pre-existing behavior of every
    caller that hasn't been updated to pass real spacing yet), HD95 is a
    voxel-grid distance and reported as "{region}_hd95_vox" -- the field is
    never silently mislabeled "_mm" for a distance that isn't actually in
    millimeters (real bug found and fixed, 2026-12-05 independent audit)."""
    pred_t = torch.from_numpy(binary_masks).unsqueeze(0).float()
    gt_t = torch.from_numpy(gt_multichannel).unsqueeze(0).float()
    dice = dice_per_channel(pred_t, gt_t)[0]
    hd95 = hausdorff95_per_channel(pred_t, gt_t, spacing=spacing)[0]
    hd95_key_suffix = "hd95_mm" if spacing is not None else "hd95_vox"
    out: dict = {}
    for i, region in enumerate(regions):
        p = binary_masks[i].astype(bool)
        g = gt_multichannel[i].astype(bool)
        tp = int((p & g).sum())
        fp_vox = int((p & ~g).sum())
        fn_vox = int((~p & g).sum())
        union = int((p | g).sum())
        out[f"{region}_dice"] = float(dice[i])
        out[f"{region}_{hd95_key_suffix}"] = float(hd95[i])
        out[f"{region}_iou"] = tp / union if union > 0 else float("nan")
        out[f"{region}_precision"] = tp / (tp + fp_vox) if (tp + fp_vox) > 0 else float("nan")
        out[f"{region}_recall"] = tp / (tp + fn_vox) if (tp + fn_vox) > 0 else float("nan")
        out[f"{region}_fp_volume_mm3"] = fp_vox * voxel_volume_mm3
        out[f"{region}_fn_volume_mm3"] = fn_vox * voxel_volume_mm3
    return out


def aggregate_metric_rows(rows: list[dict], numeric_keys: list[str] | None = None) -> dict:
    """Per-key mean over NaN/inf-safe finite values, plus an explicit count
    of how many rows were undefined/infinite for that key -- the directive's
    own requirement ("explicit counts of undefined and infinite metrics",
    "do not silently exclude difficult cases"). numeric_keys defaults to
    every key present with a numeric value in the first row."""
    if not rows:
        return {}
    keys = numeric_keys or [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    out: dict = {}
    for key in keys:
        values = [float(r[key]) for r in rows if key in r]
        finite = [v for v in values if math.isfinite(v)]
        out[f"{key}_mean"] = float(np.mean(finite)) if finite else float("nan")
        out[f"{key}_std"] = float(np.std(finite)) if len(finite) > 1 else float("nan")
        out[f"{key}_n_undefined_or_infinite"] = len(values) - len(finite)
        out[f"{key}_n_total"] = len(values)
    return out


def paired_bootstrap_ci(values_a: list[float], values_b: list[float], n_boot: int = 1000, seed: int = 42, confidence: float = 0.95) -> dict:
    """Bootstrap CI for the paired difference (b - a) over matching patients,
    excluding any pair where either side is NaN/inf (reported explicitly, not
    silently dropped from the caller's view). Used for the three pairwise
    arm comparisons in Task 8 (baseline-vs-B, baseline-vs-C, B-vs-C)."""
    if len(values_a) != len(values_b):
        raise ValueError(f"paired comparison requires equal-length series, got {len(values_a)} vs {len(values_b)}")
    pairs = [(a, b) for a, b in zip(values_a, values_b) if math.isfinite(a) and math.isfinite(b)]
    n_excluded = len(values_a) - len(pairs)
    if not pairs:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_pairs": 0, "n_excluded_undefined": n_excluded}

    diffs = np.array([b - a for a, b in pairs])
    rng = np.random.default_rng(seed)
    boot_means = np.array([rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - confidence) / 2
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1 - alpha)),
        "n_pairs": len(pairs),
        "n_excluded_undefined": n_excluded,
    }


def lesion_matching_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """One region's lesion-level metrics with the same definition as
    per_region_lesion_metrics: scipy's default (6-)connectivity, one-to-one
    matching with >= 1 shared voxel, predicted lesions visited in label order
    and each matched to the first still-unmatched overlapping ground-truth
    lesion. Built from a table of overlapping label pairs instead of one
    voxel set per lesion, so it stays fast on fragmented predictions with
    hundreds of components (tests/test_spatial_refinement.py checks both
    give identical results)."""
    from scipy import ndimage

    pred_labels, n_pred = ndimage.label(np.asarray(pred_mask) > 0)
    gt_labels, n_gt = ndimage.label(np.asarray(gt_mask) > 0)
    both = (pred_labels > 0) & (gt_labels > 0)
    pairs = np.unique(np.stack([pred_labels[both], gt_labels[both]]), axis=1) if both.any() else np.empty((2, 0), dtype=int)
    candidates: dict[int, list[int]] = {}
    for p, g in pairs.T:  # sorted by predicted label, then ground-truth label
        candidates.setdefault(int(p), []).append(int(g))
    matched_gt: set[int] = set()
    for p in range(1, n_pred + 1):
        for g in candidates.get(p, ()):
            if g not in matched_gt:
                matched_gt.add(g)
                break
    tp = len(matched_gt)
    fp = n_pred - tp
    fn = n_gt - tp
    return {
        "lesion_tp": tp, "lesion_fp": fp, "lesion_fn": fn,
        "lesion_precision": tp / (tp + fp) if (tp + fp) > 0 else float("nan"),
        "lesion_recall": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
        "n_pred_lesions": n_pred, "n_gt_lesions": n_gt,
    }


def lesion_level_precision_recall(pred_lesions: list, gt_lesions: list, min_overlap_voxels: int = 1) -> dict:
    """Lesion-level (not voxel-level) precision/recall: a predicted lesion is
    a true positive if its voxel set overlaps >= min_overlap_voxels with some
    ground-truth lesion (and vice versa for recall), matching the autoPET
    challenge's own lesion-wise convention (docs/research/autopet_2024.md).
    pred_lesions/gt_lesions: lists of objects with a `.voxel_indices`
    attribute -- a set/frozenset of flat voxel indices for that lesion
    (callers build these from oncoscope.evaluation.tumor_analytics'
    connected_components output plus the mask's flat index positions)."""
    matched_gt = set()
    tp = 0
    for p in pred_lesions:
        for gi, g in enumerate(gt_lesions):
            if gi in matched_gt:
                continue
            if len(p.voxel_indices & g.voxel_indices) >= min_overlap_voxels:
                tp += 1
                matched_gt.add(gi)
                break
    fp = len(pred_lesions) - tp
    fn = len(gt_lesions) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return {"lesion_tp": tp, "lesion_fp": fp, "lesion_fn": fn, "lesion_precision": precision, "lesion_recall": recall}
