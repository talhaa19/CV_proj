"""Gate 3 (M2-A): training pipeline quality assurance via CPU smoke tests.

Every test here verifies MECHANICAL correctness (shapes, determinism,
gradient flow, documented edge-case behavior) on synthetic or tiny tensors.
None of this is a research benchmark -- the overfitting check at the bottom
is explicitly an implementation check (can the model's parameters move at
all), not evidence about model quality on real data.
"""
from __future__ import annotations

import torch
from monai.inferers import SlidingWindowInferer
from monai.losses import DiceLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import Spacingd
from monai.utils import set_determinism

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet


# ---------------------------------------------------------------------------
# Sliding-window inference
# ---------------------------------------------------------------------------

def test_sliding_window_inference_covers_full_volume_at_a_different_size_than_training_roi():
    model = build_reference_segresnet()
    model.eval()
    inferer = SlidingWindowInferer(roi_size=(16, 16, 16), sw_batch_size=1, overlap=0.25)
    x = torch.rand(1, 4, 32, 32, 32)  # larger than roi_size -- forces real tiling
    with torch.no_grad():
        output = inferer(x, model)
    assert output.shape == (1, 3, 32, 32, 32)


def test_sliding_window_inference_is_deterministic_given_fixed_weights():
    model = build_reference_segresnet()
    model.eval()
    inferer = SlidingWindowInferer(roi_size=(16, 16, 16), sw_batch_size=1, overlap=0.25)
    torch.manual_seed(0)
    x = torch.rand(1, 4, 32, 32, 32)
    with torch.no_grad():
        out1 = inferer(x, model)
        out2 = inferer(x, model)
    assert torch.equal(out1, out2)


# ---------------------------------------------------------------------------
# Deterministic evaluation (no dropout leakage into eval mode)
# ---------------------------------------------------------------------------

def test_eval_mode_disables_dropout_and_is_reproducible():
    set_determinism(seed=123)
    model = build_reference_segresnet()  # dropout_prob=0.2
    model.eval()
    x = torch.rand(1, 4, 16, 16, 16)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2), "eval mode must be deterministic -- dropout should be inactive"


# ---------------------------------------------------------------------------
# Metric correctness against an analytically known example
# ---------------------------------------------------------------------------

def test_dice_metric_matches_hand_computed_value():
    # 1D "volume" of 4 voxels for clarity: pred has 2 positives, gt has 1,
    # they overlap in exactly 1 voxel.
    # Dice = 2*|intersection| / (|pred| + |gt|) = 2*1 / (2+1) = 2/3
    pred = torch.tensor([[[[[1.0, 1.0, 0.0, 0.0]]]]])  # (B=1, C=1, D=1, H=1, W=4)
    gt = torch.tensor([[[[[1.0, 0.0, 0.0, 0.0]]]]])
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.allclose(score, torch.tensor([2.0 / 3.0]), atol=1e-5)


def test_dice_metric_perfect_overlap_is_one():
    pred = torch.ones(1, 1, 2, 2, 2)
    gt = torch.ones(1, 1, 2, 2, 2)
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.allclose(score, torch.tensor([1.0]))


def test_dice_metric_zero_overlap_is_zero():
    pred = torch.zeros(1, 1, 2, 2, 2)
    pred[0, 0, 0, 0, 0] = 1.0
    gt = torch.zeros(1, 1, 2, 2, 2)
    gt[0, 0, 1, 1, 1] = 1.0
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.allclose(score, torch.tensor([0.0]))


# ---------------------------------------------------------------------------
# Empty-mask edge cases -- documented from actual observed behavior, not assumed
# ---------------------------------------------------------------------------

def test_dice_metric_empty_vs_empty_documented_behavior():
    """MONAI's DiceMetric, by default (ignore_empty=True), EXCLUDES an
    empty-vs-empty case from the batch average entirely (returns NaN for
    that sample, which 'mean_batch' reduction then propagates as NaN) rather
    than scoring it as a trivially-correct 1.0. Any code that aggregates
    Dice across patients MUST filter NaN before averaging, or a single
    empty-ground-truth patient will silently poison the whole mean."""
    pred = torch.zeros(1, 1, 2, 2, 2)
    gt = torch.zeros(1, 1, 2, 2, 2)
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.isnan(score).all(), (
        "if this ever fails, MONAI's empty-mask convention changed -- update "
        "oncoscope.evaluation.metrics to match the new behavior explicitly"
    )


def test_hausdorff95_empty_vs_empty_documented_behavior():
    """Hausdorff distance is mathematically undefined with no foreground
    points in one or both masks. Documenting MONAI's actual returned value
    here rather than assuming -- downstream aggregation must handle it the
    same way as the Dice NaN case above."""
    pred = torch.zeros(1, 1, 4, 4, 4)
    gt = torch.zeros(1, 1, 4, 4, 4)
    metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.isnan(score).all()


def test_hausdorff95_one_sided_empty_documented_behavior():
    """Prediction has foreground, ground truth does not (a pure false-positive
    case). Confirmed empirically to return +inf here, NOT NaN like the
    symmetric both-empty case above -- a real, distinct gotcha: code that
    only filters NaN before averaging will let this inf silently poison the
    mean. Aggregation must check for both."""
    pred = torch.zeros(1, 1, 4, 4, 4)
    pred[0, 0, 0, 0, 0] = 1.0
    gt = torch.zeros(1, 1, 4, 4, 4)
    metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean_batch")
    score = metric(pred, gt)
    assert torch.isinf(score).all(), (
        "if this ever fails, MONAI's one-sided-empty convention changed -- "
        "update the aggregation gotcha note and oncoscope.evaluation.metrics"
    )


# ---------------------------------------------------------------------------
# Inverse spatial transforms -- round-trip principle, not full MONAI Invertd
# ---------------------------------------------------------------------------

def test_spacing_roundtrip_recovers_original_shape():
    """This tests the PRINCIPLE that resampling is invertible (forward to an
    isotropic grid, then back to the original spacing recovers the original
    shape within one voxel), via two explicit Spacingd calls. It does NOT
    exercise MONAI's native Invertd/TraceableTransform meta-tracking -- that
    is not yet wired into oncoscope.preprocessing and should be called out
    as a gap, not assumed solved, before predictions are ever mapped back to
    a patient's native space for real evaluation or clinical review."""
    original_spacing = (1.5, 1.5, 5.0)
    data = {
        "image": torch.rand(1, 20, 20, 10),
        "image_meta_dict": {"pixdim": [1.0, *original_spacing, 1.0]},
    }
    forward = Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear")
    resampled = forward({"image": data["image"].numpy().astype("float32")} | {})
    # Spacingd needs an affine to know the original spacing; build one directly.
    import numpy as np
    from monai.data import MetaTensor

    affine = np.diag([*original_spacing, 1.0])
    img = MetaTensor(torch.rand(1, 20, 20, 10), affine=torch.as_tensor(affine, dtype=torch.float64))

    to_iso = Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear")
    iso = to_iso({"image": img})["image"]

    back_to_original = Spacingd(keys=["image"], pixdim=original_spacing, mode="bilinear")
    recovered = back_to_original({"image": iso})["image"]

    assert tuple(recovered.shape[-3:]) == tuple(img.shape[-3:]), (
        "spacing round-trip did not recover the original voxel grid size"
    )


# ---------------------------------------------------------------------------
# Prediction / ground-truth alignment (shape contract, not geometry -- see
# oncoscope.validation.checks.image_mask_alignment for the real-data version)
# ---------------------------------------------------------------------------

def test_model_output_shape_matches_target_shape_contract():
    model = build_reference_segresnet()
    model.eval()
    x = torch.rand(1, 4, 16, 16, 16)
    target = torch.zeros(1, 3, 16, 16, 16)
    with torch.no_grad():
        pred = model(x)
    assert pred.shape == target.shape


# ---------------------------------------------------------------------------
# Tiny overfitting sanity check -- IMPLEMENTATION CHECK ONLY, not a benchmark
# ---------------------------------------------------------------------------

def test_model_can_overfit_a_single_tiny_patch():
    """Proves the training loop can move parameters toward a provided target
    at all (optimizer wiring, loss wiring, gradient flow all actually work
    end to end). This is NOT evidence the model will learn anything on real
    data, and the patch/target here are synthetic. Labeled explicitly so it
    is never mistaken for a research result.

    The target is a simple solid cube, not i.i.d. voxel noise. First attempt
    used pure random noise and the loss barely moved in 40 steps -- not a
    gradient-wiring bug, but a bad test design: a CNN's spatial inductive
    bias (smooth local kernels) actively fights memorizing high-frequency
    noise, so "can it overfit" has to be asked with a target the architecture
    can plausibly represent, same as any real segmentation mask would be."""
    set_determinism(seed=0)
    model = build_reference_segresnet()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = DiceLoss(sigmoid=True, squared_pred=True, to_onehot_y=False, smooth_nr=0, smooth_dr=1e-5)

    x = torch.rand(1, 4, 16, 16, 16)
    target = torch.zeros(1, 3, 16, 16, 16)
    target[:, :, 4:12, 4:12, 4:12] = 1.0  # one solid, spatially coherent cube

    losses = []
    for _ in range(60):
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5, (
        f"loss did not drop substantially on a single overfit patch "
        f"(start={losses[0]:.4f}, end={losses[-1]:.4f}) -- check optimizer/gradient wiring"
    )
