"""Teacher-student feature-distillation architecture for missing-modality
robustness (CLAUDE.md scope: missing-modality robustness via distillation).

Teacher: complete-modality SegResNet (the acquired MONAI checkpoint, frozen).
Student: a second SegResNet of identical architecture, trained on
missing-modality inputs (zero-filled) to match the teacher's intermediate
encoder features in addition to its own segmentation loss.

IMPORTANT: this module is implementation + gradient-correctness verification
ONLY. No real training run has happened -- see tests/test_distillation.py and
docs/handoff/SESSION_REPORT_*.md for the IMPLEMENTED-BUT-UNTESTED vs VERIFIED
distinction. Do not present this as a trained or evaluated student model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from oncoscope.models.baseline.segresnet_reference import REFERENCE_CONFIG, build_reference_segresnet


class FeatureExtractingSegResNet(nn.Module):
    """Wraps build_reference_segresnet() and additionally exposes the
    bottleneck encoder feature map via a forward hook, without modifying
    MONAI's SegResNet internals."""

    def __init__(self):
        super().__init__()
        self.model = build_reference_segresnet()
        self._feature: torch.Tensor | None = None
        # MONAI's SegResNet encoder is self.model.down_layers; the last
        # down-sampling stage's output is the bottleneck feature map used
        # for distillation (highest-level semantic features).
        self.model.down_layers[-1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._feature = output

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.model(x)
        assert self._feature is not None, "forward hook did not fire"
        return logits, self._feature


@dataclass
class DistillationLossOutput:
    total: torch.Tensor
    segmentation: torch.Tensor
    distillation: torch.Tensor


def feature_alignment_loss(student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
    """MSE between spatially-matched intermediate features. Teacher is
    assumed frozen (no grad required on its side)."""
    if student_features.shape != teacher_features.shape:
        raise ValueError(f"shape mismatch: student {student_features.shape} vs teacher {teacher_features.shape}")
    return F.mse_loss(student_features, teacher_features.detach())


def combined_distillation_loss(
    student_logits: torch.Tensor,
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    target: torch.Tensor,
    distillation_weight: float = 0.5,
) -> DistillationLossOutput:
    seg_loss = F.binary_cross_entropy_with_logits(student_logits, target)
    distill_loss = feature_alignment_loss(student_features, teacher_features)
    total = seg_loss + distillation_weight * distill_loss
    return DistillationLossOutput(total=total, segmentation=seg_loss, distillation=distill_loss)


def build_teacher_student_pair(
    teacher_checkpoint_state_dict: dict | None = None,
    student_init_state_dict: dict | None = None,
) -> tuple[FeatureExtractingSegResNet, FeatureExtractingSegResNet]:
    """student_init_state_dict: if given, the student starts from these
    weights instead of a random init -- the directive's own preference
    ("initializing the student from compatible pretrained weights to reduce
    GPU requirements"). Typically the same pretrained checkpoint as the
    teacher's, since both share REFERENCE_CONFIG's architecture; passing
    the teacher's own state dict here is the common case, but the parameter
    is independent so a different compatible checkpoint could be used."""
    teacher = FeatureExtractingSegResNet()
    if teacher_checkpoint_state_dict is not None:
        teacher.model.load_state_dict(teacher_checkpoint_state_dict, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    student = FeatureExtractingSegResNet()  # trainable, same architecture
    if student_init_state_dict is not None:
        student.model.load_state_dict(student_init_state_dict, strict=True)
    return teacher, student


@torch.no_grad()
def student_only_inference(student: FeatureExtractingSegResNet, x: torch.Tensor) -> torch.Tensor:
    """Inference using only the student -- no teacher object needs to exist
    at all for this call to work, confirming the student is independently
    deployable once trained (the teacher is a training-time-only
    dependency). Returns segmentation logits; the forward hook still fires
    internally (harmless) but its captured feature is discarded here."""
    student.eval()
    logits, _ = student(x)
    return logits
