"""Gradient-correctness verification for the teacher/student distillation
scaffold (Task 4). This is a CPU correctness test on tiny synthetic patches
-- it proves gradients flow, it does NOT constitute a trained or evaluated
distillation result. See oncoscope/models/improved/distillation.py.
"""
from __future__ import annotations

import torch

from oncoscope.models.improved.distillation import build_teacher_student_pair, combined_distillation_loss


def test_teacher_is_frozen_student_is_trainable():
    teacher, student = build_teacher_student_pair()
    assert all(not p.requires_grad for p in teacher.parameters())
    assert all(p.requires_grad for p in student.parameters())


def test_forward_hook_captures_matching_feature_shapes():
    teacher, student = build_teacher_student_pair()
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        _, teacher_feat = teacher(x)
    _, student_feat = student(x)
    assert teacher_feat.shape == student_feat.shape


def test_gradients_flow_through_both_segmentation_and_distillation_terms():
    teacher, student = build_teacher_student_pair()
    x = torch.randn(1, 4, 32, 32, 32)
    target = (torch.rand(1, 3, 32, 32, 32) > 0.5).float()

    with torch.no_grad():
        _, teacher_feat = teacher(x)

    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
    optimizer.zero_grad()
    student_logits, student_feat = student(x)
    loss = combined_distillation_loss(student_logits, student_feat, teacher_feat, target)
    loss.total.backward()

    grad_norms = [p.grad.norm().item() for p in student.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms), "no gradient reached any student parameter"

    # bypassing the distillation term entirely must still produce gradients
    # (segmentation loss alone is sufficient) -- proves the distillation term
    # is additive, not load-bearing for basic gradient flow.
    optimizer.zero_grad()
    student_logits2, _ = student(x)
    seg_only = torch.nn.functional.binary_cross_entropy_with_logits(student_logits2, target)
    seg_only.backward()
    assert any(p.grad is not None and p.grad.norm().item() > 0 for p in student.parameters())


def test_distillation_term_actually_changes_gradients():
    """If this failed, the distillation loss term would be silently
    disconnected from the graph (e.g. via an accidental .detach())."""
    teacher, student = build_teacher_student_pair()
    x = torch.randn(1, 4, 32, 32, 32)
    target = (torch.rand(1, 3, 32, 32, 32) > 0.5).float()

    with torch.no_grad():
        _, teacher_feat = teacher(x)

    student_logits, student_feat = student(x)
    seg_loss = torch.nn.functional.binary_cross_entropy_with_logits(student_logits, target)
    seg_loss.backward(retain_graph=True)
    seg_only_grads = [p.grad.clone() for p in student.parameters() if p.grad is not None]

    for p in student.parameters():
        if p.grad is not None:
            p.grad.zero_()

    out = combined_distillation_loss(student_logits, student_feat, teacher_feat, target, distillation_weight=5.0)
    out.total.backward()
    combined_grads = [p.grad.clone() for p in student.parameters() if p.grad is not None]

    differs = any(not torch.allclose(a, b) for a, b in zip(seg_only_grads, combined_grads))
    assert differs, "distillation term had no measurable effect on gradients"
