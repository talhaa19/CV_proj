"""Lesion-Presence-Guided Reliability Module (LGRM) -- AdaMM paper Section
3.3, Eq. 15-19. Re-implemented from the paper's equations, not copied from
the official repo -- see oncoscope/models/adamm/__init__.py.

HONEST NOTE: this module's lesion-type convention is the paper's own
(NET/ED/ET -- three largely disjoint raw regions), NOT this project's
established WT/TC/ET convention elsewhere (oncoscope.preprocessing's
overlapping composite regions). Reconciling the two is a data-pipeline
concern for whenever the Pretreat-MetsToBrain-Masks dataset actually arrives
(see docs/handoff/ADAMM_DATASET_ACQUISITION.md) and is deliberately left
for that step, not guessed at here.

HONEST NOTE on Eq. 18: the paper's rendered equation writes the weighted
Dice LOSS term as a direct weighted sum of Dice (similarity) scores, with no
visible "1 -" term, which would make it something to maximize, not minimize
-- inconsistent with it being presented as one of several loss terms summed
into a joint objective to be minimized (Eq. 19/20). This module implements
the standard, sensible reading of a "probability-weighted Dice loss":
weight_i * (1 - soft_dice_coefficient_i), summed over lesion types and
batch-averaged -- documented as an interpretation of a likely rendering
artifact, not a verified match to the paper's literal symbol.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

LESION_TYPES = ("NET", "ED", "ET")  # the paper's BraTS-2018-style taxonomy (Section 3.3)
N_LESION_TYPES = len(LESION_TYPES)


class LesionPresenceHead(nn.Module):
    """Eq. 15: two 3x3x3 convs (first with BatchNorm+ReLU) producing a
    per-lesion-type probability VOLUME q, then a separate branch (global
    average pool + sigmoid) producing the scalar presence probabilities
    p_hat used for gating and the classification loss."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm3d(in_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv_out = nn.Conv3d(in_channels, N_LESION_TYPES, kernel_size=1)

    def forward(self, u2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """u2: (B, C, H, W, D) decoder feature (this module's documented
        reading of "the u2 feature from the decoder's quadratic upsampling"
        -- see oncoscope.models.adamm.model for which decoder stage is
        passed in as u2). Returns (q, p_hat): q is the per-lesion-type
        probability volume (B, 3, H, W, D) after a sigmoid (Eq. 15 defines
        q before the GAP+sigmoid that produces p_hat; this implementation
        also sigmoids q itself so it is a valid per-voxel probability map
        usable directly as S* in Eq. 16, rather than leaving q as raw
        logits that Eq. 16's elementwise multiply would then apply to
        nonsensically)."""
        z = self.act(self.bn(self.conv1(u2)))
        q_logits = self.conv_out(z)
        q = torch.sigmoid(q_logits)
        p_hat = torch.sigmoid(F.adaptive_avg_pool3d(q_logits, 1).flatten(1))  # Eq. 15: GAP on q (pre-sigmoid logits), then sigmoid
        return q, p_hat


def gate_segmentation_by_presence(segmentation: torch.Tensor, p_hat: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Eq. 16: S* = g (x) S, where g_{b,i} = 1[p_hat_{b,i} > threshold]."""
    gate = (p_hat > threshold).float()  # (B, 3)
    return segmentation * gate.view(*gate.shape, 1, 1, 1)


def _soft_dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-(batch, lesion-type) soft Dice coefficient over the spatial
    dims -- pred, target: (B, 3, H, W, D). Returns (B, 3)."""
    dims = tuple(range(2, pred.dim()))
    intersection = (pred * target).sum(dim=dims)
    union = pred.sum(dim=dims) + target.sum(dim=dims)
    return (2 * intersection + eps) / (union + eps)


@dataclass
class LGRMLossOutput:
    total: torch.Tensor
    dice_full: torch.Tensor
    dice_miss: torch.Tensor
    cls_full: torch.Tensor
    cls_miss: torch.Tensor


def presence_weights(p_hat: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
    """Eq. 17: w = |p_hat - y_cls| + 1 -- larger when the model's presence
    prediction disagrees with the ground truth (confident false positive
    or false negative), per-lesion-type, per-batch-item. (B, 3)."""
    return (p_hat - y_cls).abs() + 1.0


def lgrm_loss(
    q_full: torch.Tensor, p_hat_full: torch.Tensor,
    q_miss: torch.Tensor, p_hat_miss: torch.Tensor,
    ground_truth: torch.Tensor,
) -> LGRMLossOutput:
    """Eq. 15-19. q_full/q_miss: (B, 3, H', W', D') per-lesion-type
    probability volumes from the complete-modality (teacher) and
    missing-modality (student) branches respectively -- H'/W'/D' is
    whatever decoder stage feeds LesionPresenceHead (the paper's "u2", an
    intermediate, not-yet-full-resolution decoder feature), which is why
    this function resizes q_full/q_miss up to ground_truth's spatial size
    before computing Dice: the two are not guaranteed to already match, and
    Eq. 16's own use of q (gating a "final segmentation output" S*) only
    makes sense at full resolution. ground_truth: (B, 3, H, W, D) binary
    masks in the same NET/ED/ET channel order, at full resolution. y_cls
    (Eq. 19's hard labels) is derived here via max-pooling ground_truth over
    the spatial dims, as the paper specifies ("obtained by max pooling the
    ground-truth segmentation masks")."""
    y_cls = F.adaptive_max_pool3d(ground_truth, 1).flatten(1)  # (B, 3), hard 0/1 presence labels

    w_full = presence_weights(p_hat_full, y_cls)
    w_miss = presence_weights(p_hat_miss, y_cls)

    target_size = ground_truth.shape[2:]
    q_full_resized = q_full if q_full.shape[2:] == target_size else F.interpolate(q_full, size=target_size, mode="trilinear", align_corners=False)
    q_miss_resized = q_miss if q_miss.shape[2:] == target_size else F.interpolate(q_miss, size=target_size, mode="trilinear", align_corners=False)

    dice_full_per_type = 1.0 - _soft_dice_coefficient(q_full_resized, ground_truth)  # (B, 3)
    dice_miss_per_type = 1.0 - _soft_dice_coefficient(q_miss_resized, ground_truth)

    loss_dice_full = (w_full * dice_full_per_type).mean()
    loss_dice_miss = (w_miss * dice_miss_per_type).mean()
    loss_cls_full = F.binary_cross_entropy(p_hat_full, y_cls)
    loss_cls_miss = F.binary_cross_entropy(p_hat_miss, y_cls)

    total = loss_dice_full + loss_dice_miss + loss_cls_full + loss_cls_miss  # Eq. 19
    return LGRMLossOutput(total=total, dice_full=loss_dice_full, dice_miss=loss_dice_miss, cls_full=loss_cls_full, cls_miss=loss_cls_miss)
