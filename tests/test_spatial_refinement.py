"""Unit tests for oncoscope.postprocessing.spatial_refinement and the fast
lesion-matching metric it is evaluated with. Synthetic arrays only."""
from __future__ import annotations

import numpy as np
import pytest

from oncoscope.evaluation.metrics import lesion_matching_metrics, per_region_lesion_metrics
from oncoscope.postprocessing.spatial_refinement import (
    RefinementConfig,
    anatomical_foreground,
    label_map_to_masks,
    masks_to_label_map,
    refine_segmentation,
)

SHAPE = (40, 40, 40)
FILTER = RefinementConfig("C", foreground_mask=True, core_min_volume_mm3=5.0, edema_min_volume_mm3=50.0)


def _empty() -> np.ndarray:
    return np.zeros((3, *SHAPE), dtype=np.uint8)


def _brain() -> np.ndarray:
    foreground = np.zeros(SHAPE, dtype=bool)
    foreground[2:38, 2:38, 2:38] = True
    return foreground


def _lesion_with_edema(masks: np.ndarray) -> None:
    """A realistic lesion: ET core, a NET centre and an ED shell, touching."""
    masks[1, 10:20, 10:20, 10:20] = 1  # ED shell (1000 voxels before the core is carved out)
    masks[1, 13:17, 13:17, 13:17] = 0
    masks[2, 13:17, 13:17, 13:17] = 1  # ET
    masks[2, 14:16, 14:16, 14:16] = 0
    masks[0, 14:16, 14:16, 14:16] = 1  # NET


def test_empty_prediction_stays_empty():
    refined, report = refine_segmentation(_empty(), _brain(), 1.0, FILTER)
    assert refined.shape == (3, *SHAPE) and not refined.any()
    assert report.n_components_considered == 0 and report.removed_components == []


def test_small_genuine_core_is_kept_and_isolated_edema_fragment_removed():
    masks = _empty()
    _lesion_with_edema(masks)
    masks[2, 30:32, 30:32, 30:32] = 1  # 8 mm^3 enhancing focus: a possible tiny metastasis
    masks[1, 30:33, 5:8, 30:32] = 1  # 18 mm^3 isolated edema-only fragment
    refined, report = refine_segmentation(masks, _brain(), 1.0, FILTER)
    assert refined[2, 30:32, 30:32, 30:32].all(), "a core component above the core threshold must survive"
    assert not refined[1, 30:33, 5:8, 30:32].any(), "the isolated edema-only fragment is below 50 mm^3"
    assert [c["kind"] for c in report.removed_components] == ["edema_only"]
    assert report.removed_components[0]["volume_mm3"] == 18.0
    # The edema threshold never applies to a component with a core: 8 mm^3 < 1000 mm^3 but kept.
    lenient_core = RefinementConfig("C", core_min_volume_mm3=1.0, edema_min_volume_mm3=1000.0)
    refined, _ = refine_segmentation(masks, _brain(), 1.0, lenient_core)
    assert refined[2, 30:32, 30:32, 30:32].all()


def test_core_component_below_core_threshold_is_removed():
    masks = _empty()
    masks[2, 30:32, 30:32, 30:32] = 1  # 8 mm^3
    strict = RefinementConfig("C", core_min_volume_mm3=10.0, edema_min_volume_mm3=50.0)
    refined, report = refine_segmentation(masks, _brain(), 1.0, strict)
    assert not refined.any()
    assert report.removed_components[0]["kind"] == "core"


def test_thresholds_use_physical_volume_not_voxel_counts():
    masks = _empty()
    masks[1, 30:33, 30:33, 30:34] = 1  # 36 voxels, edema only
    _, at_1mm3 = refine_segmentation(masks, _brain(), 1.0, FILTER)  # 36 mm^3 < 50
    _, at_2mm3 = refine_segmentation(masks, _brain(), 2.0, FILTER)  # 72 mm^3 >= 50
    assert len(at_1mm3.removed_components) == 1 and at_1mm3.removed_components[0]["volume_mm3"] == 36.0
    assert at_2mm3.removed_components == []


def test_kept_lesions_keep_exact_labels_and_nothing_is_added():
    masks = _empty()
    _lesion_with_edema(masks)
    masks[1, 30:32, 30:32, 30:32] = 1  # removed edema fragment
    refined, _ = refine_segmentation(masks, _brain(), 1.0, FILTER)
    assert np.array_equal(refined[:, 10:20, 10:20, 10:20], masks[:, 10:20, 10:20, 10:20])
    assert (refined <= masks).all(), "refinement may only remove voxels"
    assert refined.sum(axis=0).max() <= 1, "classes stay mutually exclusive"
    assert refined.dtype == np.uint8


def test_diagonal_fragment_stays_attached_to_its_lesion():
    masks = _empty()
    _lesion_with_edema(masks)
    masks[1, 20, 20, 20] = 1  # touches the lesion only at a corner
    refined, report = refine_segmentation(masks, _brain(), 1.0, FILTER)
    assert refined[1, 20, 20, 20] == 1
    assert report.removed_components == []


def test_input_masks_are_never_modified():
    masks = _empty()
    _lesion_with_edema(masks)
    masks[1, 30:32, 30:32, 30:32] = 1
    masks[1, 0, 0, 0] = 1  # outside the brain
    before = masks.copy()
    refine_segmentation(masks, _brain(), 1.0, FILTER)
    assert np.array_equal(masks, before)


def test_foreground_masking_removes_only_voxels_outside_the_brain():
    masks = _empty()
    _lesion_with_edema(masks)
    masks[1, 0:2, 0:2, 0:2] = 1  # outside the 2..38 brain box
    only_foreground = RefinementConfig("B", foreground_mask=True)
    refined, report = refine_segmentation(masks, _brain(), 1.0, only_foreground)
    assert not refined[1, 0:2, 0:2, 0:2].any()
    assert report.removed_outside_foreground_voxels == {"NET": 0, "ED": 8, "ET": 0}
    assert np.array_equal(refined[:, 2:, 2:, 2:], masks[:, 2:, 2:, 2:])


def test_anatomical_foreground_unions_modalities_and_fills_interior_holes():
    t1 = np.zeros(SHAPE, dtype=np.float32)
    t1[5:35, 5:35, 5:35] = 100.0
    t1[18:22, 18:22, 18:22] = 0.0  # zero-valued voxels inside the brain
    flair = np.zeros(SHAPE, dtype=np.float32)
    flair[35:37, 5:35, 5:35] = 50.0  # extends the brain on one side
    foreground = anatomical_foreground([t1, flair])
    assert foreground[20, 20, 20], "interior zeros are inside the brain"
    assert foreground[36, 20, 20] and not foreground[38, 20, 20]
    with pytest.raises(ValueError):
        anatomical_foreground([])


def test_invalid_inputs_are_rejected():
    masks = _empty()
    masks[0, 5, 5, 5] = masks[1, 5, 5, 5] = 1
    with pytest.raises(ValueError, match="overlap"):
        refine_segmentation(masks, _brain(), 1.0, FILTER)
    with pytest.raises(ValueError, match="empty"):
        refine_segmentation(_empty(), np.zeros(SHAPE, dtype=bool), 1.0, FILTER)
    with pytest.raises(ValueError, match="foreground"):
        refine_segmentation(_empty(), None, 1.0, FILTER)
    with pytest.raises(ValueError):
        refine_segmentation(_empty(), _brain(), 0.0, FILTER)
    with pytest.raises(ValueError):
        RefinementConfig("bad", core_min_volume_mm3=-1.0)
    # Without foreground masking or thresholds, refinement is the identity.
    masks = _empty()
    _lesion_with_edema(masks)
    identity, _ = refine_segmentation(masks, None, 1.0, RefinementConfig("A", foreground_mask=False))
    assert np.array_equal(identity, masks)


def test_label_map_round_trip():
    masks = _empty()
    _lesion_with_edema(masks)
    labels = masks_to_label_map(masks)
    assert set(np.unique(labels)) == {0, 1, 2, 3}
    assert np.array_equal(label_map_to_masks(labels), masks)


def test_fast_lesion_matching_equals_the_existing_lesion_metrics():
    rng = np.random.default_rng(20261206)
    for _ in range(5):
        pred = rng.random((24, 24, 24)) > 0.93
        gt = rng.random((24, 24, 24)) > 0.95
        fast = lesion_matching_metrics(pred, gt)
        reference = per_region_lesion_metrics(pred[None].astype(np.uint8), gt[None].astype(np.uint8), 1.0, regions=("WT",))
        for key in ("lesion_tp", "lesion_fp", "lesion_fn", "lesion_recall"):
            assert fast[key] == reference[f"WT_{key}"]
        assert fast["n_pred_lesions"] == reference["WT_n_pred_lesions"]
        assert fast["n_gt_lesions"] == reference["WT_n_gt_lesions"]
    empty = lesion_matching_metrics(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))
    assert empty["n_gt_lesions"] == 0 and np.isnan(empty["lesion_recall"])
