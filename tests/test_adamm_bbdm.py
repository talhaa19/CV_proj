"""Bounded CPU correctness tests for BBDM (AdaMM paper Section 3.1, Eq. 1-4)
-- synthetic tensors, gradient-flow and documented-interpretation checks
only (no numerical match to the unavailable official implementation)."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.bbdm import (
    BottleneckDiscriminator,
    adversarial_loss,
    bbdm_loss,
    discriminator_separation_loss,
    global_style_matching_loss,
    student_fool_discriminator_loss,
)


def test_gsme_loss_is_zero_when_student_exactly_matches_teacher():
    enc = torch.randn(1, 8, 4, 4, 4)
    dec = torch.randn(1, 8, 4, 4, 4)
    bottleneck = torch.randn(1, 8, 4, 4, 4)
    out = global_style_matching_loss(enc.clone(), dec.clone(), enc, dec, bottleneck)
    assert torch.allclose(out.loss, torch.tensor(0.0), atol=1e-5)


def test_gsme_loss_is_positive_and_differentiable_when_student_differs():
    student_enc = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    student_dec = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    teacher_enc = torch.randn(1, 8, 4, 4, 4)
    teacher_dec = torch.randn(1, 8, 4, 4, 4)
    teacher_bn = torch.randn(1, 8, 4, 4, 4)
    out = global_style_matching_loss(student_enc, student_dec, teacher_enc, teacher_dec, teacher_bn)
    assert out.loss.item() > 0.0
    out.loss.backward()
    assert student_enc.grad is not None and torch.isfinite(student_enc.grad).all()
    assert student_dec.grad is not None and torch.isfinite(student_dec.grad).all()


def test_gsme_handles_mismatched_spatial_sizes_via_pooling():
    # encoder feature at a coarser spatial size than decoder/bottleneck -- common in practice since
    # these come from different stages of the network.
    student_enc = torch.randn(1, 8, 2, 2, 2)
    student_dec = torch.randn(1, 8, 4, 4, 4)
    teacher_enc = torch.randn(1, 8, 2, 2, 2)
    teacher_dec = torch.randn(1, 8, 4, 4, 4)
    teacher_bn = torch.randn(1, 8, 4, 4, 4)
    out = global_style_matching_loss(student_enc, student_dec, teacher_enc, teacher_dec, teacher_bn)
    assert torch.isfinite(out.loss)


def test_gsme_handles_non_cubic_mismatched_spatial_sizes():
    """Real bug, found via scripts/run_adamm_feasibility_probe.py at the
    paper's actual non-cubic 160x192x168 input resolution: to_common()
    pooled to a cube-root-derived target shape, which either errors or
    silently distorts the aspect ratio once any feature map isn't cubic.
    Fixed to pool to the smallest map's own actual (h, w, d) shape."""
    student_enc = torch.randn(1, 8, 3, 5, 4)  # deliberately non-cubic in all three dims
    student_dec = torch.randn(1, 8, 6, 10, 8)
    teacher_enc = torch.randn(1, 8, 3, 5, 4)
    teacher_dec = torch.randn(1, 8, 6, 10, 8)
    teacher_bn = torch.randn(1, 8, 6, 10, 8)
    out = global_style_matching_loss(student_enc, student_dec, teacher_enc, teacher_dec, teacher_bn)
    assert torch.isfinite(out.loss)


def test_gradient_does_not_flow_into_teacher_through_gsme():
    """The teacher must be a fixed distillation target -- GSME detaches the
    teacher side (see global_style_matching_loss's F.mse_loss(s, t.detach())),
    so no gradient should reach it even if it requires_grad=True."""
    student_enc = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    student_dec = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    teacher_enc = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    teacher_dec = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    teacher_bn = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    out = global_style_matching_loss(student_enc, student_dec, teacher_enc, teacher_dec, teacher_bn)
    out.loss.backward()
    assert teacher_enc.grad is None
    assert teacher_dec.grad is None
    assert teacher_bn.grad is None


def test_discriminator_output_shape_and_gradient_flow():
    disc = BottleneckDiscriminator(channels=16)
    x = torch.randn(2, 16, 4, 4, 4)
    out = disc(x)
    assert out.shape == (2, 1)
    out.sum().backward()
    for p in disc.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_adversarial_loss_is_finite_and_differentiable_wrt_student_and_discriminator():
    disc = BottleneckDiscriminator(channels=8)
    f_teacher = torch.randn(1, 8, 4, 4, 4)  # teacher side: no grad needed to flow back into the backbone here
    f_student = torch.randn(1, 8, 4, 4, 4, requires_grad=True)
    loss = adversarial_loss(disc, f_teacher, f_student)
    assert torch.isfinite(loss)
    loss.backward()
    assert f_student.grad is not None and torch.isfinite(f_student.grad).all()
    for p in disc.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_bbdm_loss_combines_gsme_and_adversarial_correctly():
    disc = BottleneckDiscriminator(channels=8)
    shape = (1, 8, 4, 4, 4)
    student_enc, student_dec, student_garm = (torch.randn(*shape) for _ in range(3))
    teacher_enc, teacher_dec, teacher_bn, teacher_garm = (torch.randn(*shape) for _ in range(4))
    out = bbdm_loss(disc, student_enc, student_dec, student_garm, teacher_enc, teacher_dec, teacher_bn, teacher_garm, lambda_adv=2.0, theta_gsme=3.0)
    expected_total = 2.0 * out.adversarial + out.gsme
    assert torch.allclose(out.total, expected_total, atol=1e-5)
    assert torch.isfinite(out.total)


def test_bbdm_loss_adversarial_component_is_the_student_fooling_term_not_the_old_joint_one():
    """Real bug fixed (2026-12-05 independent audit): bbdm_loss used to call the single joint
    adversarial_loss here, whose gradient was backwards for the student. Confirms it now matches
    student_fool_discriminator_loss exactly, not the old function."""
    disc = BottleneckDiscriminator(channels=8)
    shape = (1, 8, 4, 4, 4)
    student_enc, student_dec, student_garm = (torch.randn(*shape) for _ in range(3))
    teacher_enc, teacher_dec, teacher_bn, teacher_garm = (torch.randn(*shape) for _ in range(4))
    out = bbdm_loss(disc, student_enc, student_dec, student_garm, teacher_enc, teacher_dec, teacher_bn, teacher_garm)
    assert torch.allclose(out.adversarial, student_fool_discriminator_loss(disc, student_garm), atol=1e-6)


def test_student_fool_discriminator_loss_gradient_descent_increases_d_student():
    """Verifies the gradient DIRECTION is correct for the student's own objective: taking
    gradient-descent steps on f_student using ONLY this loss should increase D(student) over
    iterations (the student learning to look more "real"/teacher-like to the discriminator),
    not decrease it the way the old joint adversarial_loss's student-side gradient did."""
    torch.manual_seed(0)
    disc = BottleneckDiscriminator(channels=8)
    for p in disc.parameters():
        p.requires_grad_(False)
    f_student = torch.randn(1, 8, 4, 4, 4, requires_grad=True)

    def d_value():
        with torch.no_grad():
            return torch.sigmoid(disc(f_student)).mean().item()

    d_before = d_value()
    for _ in range(20):
        loss = student_fool_discriminator_loss(disc, f_student)
        loss.backward()
        with torch.no_grad():
            f_student -= 0.5 * f_student.grad
        f_student.grad = None
    d_after = d_value()
    assert d_after > d_before


def test_discriminator_separation_loss_gradient_descent_separates_teacher_from_student():
    """Verifies the discriminator's own objective, trained in isolation (parameter isolation --
    only the discriminator's parameters are updated here, matching the independent audit's
    explicit ask to verify this), correctly learns to push D(teacher) up and D(student) down."""
    torch.manual_seed(0)
    disc = BottleneckDiscriminator(channels=8)
    optimizer = torch.optim.Adam(disc.parameters(), lr=0.05)
    f_teacher = torch.randn(1, 8, 4, 4, 4)
    f_student = torch.randn(1, 8, 4, 4, 4)

    def d_values():
        with torch.no_grad():
            return torch.sigmoid(disc(f_teacher)).mean().item(), torch.sigmoid(disc(f_student)).mean().item()

    d_teacher_before, d_student_before = d_values()
    for _ in range(30):
        optimizer.zero_grad()
        loss = discriminator_separation_loss(disc, f_teacher, f_student)
        loss.backward()
        optimizer.step()
    d_teacher_after, d_student_after = d_values()
    assert d_teacher_after > d_teacher_before
    assert d_student_after < d_student_before
