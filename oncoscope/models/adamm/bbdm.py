"""Bi-Bottleneck Distillation Module (BBDM) -- AdaMM paper Section 3.1,
Eq. 1-4. Re-implemented from the paper's equations, not copied from the
official repo -- see oncoscope/models/adamm/__init__.py.

HONEST NOTE ON AN AMBIGUOUS EQUATION: Eq. 1-2 (the Global Style Matching
sub-module, GSME) describe three Gram-style correlation matrices
M1 = G_enc G_dec^T, M2 = G_enc G_t^T, M3 = G_dec G_t^T over reshaped feature
maps G_enc, G_t, G_dec, with an MSE distillation loss comparing the
"teacher" and "student" versions of these M matrices (Eq. 2's superscripts
f/m). The arXiv HTML extraction of this section does not unambiguously
specify what G_t is relative to G_enc/G_dec (which this module's own
Section 3 text identifies as the *student's* fused-encoder and
first-decoder features) -- whether G_t is a separate teacher-side signal
reused as a shared anchor for both branches, or something else. This
module's interpretation, stated plainly rather than silently assumed to
match the official implementation: G_t is the TEACHER's own bottleneck
feature map (reshaped the same way), used as a shared, fixed-per-forward-
pass anchor that BOTH the teacher's own (G_enc, G_dec) and the student's
own (G_enc, G_dec) are correlated against -- so M2/M3 measure "how does this
branch's encoder/decoder style relate to the teacher's global style," and
the distillation loss asks the student's version of that relationship to
match the teacher's own. This is a defensible reading of "Global Style
Matching," not a guaranteed reproduction of the paper's exact intent.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _flatten_spatial(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W, D) -> (B, C, H*W*D), the paper's reshape into a
    two-dimensional (per-batch) tensor ahead of the Gram-matrix products."""
    b, c = x.shape[:2]
    return x.reshape(b, c, -1)


def _gram_like(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """M = G_a G_b^T (per Eq. 1), for already-flattened (B, C, N) tensors --
    if spatial sizes differ, b is adaptively pooled to a's spatial size
    first (the paper's own f_enc fuses a max-pooled penultimate stage with
    the bottleneck specifically to reconcile differing spatial sizes before
    this step; the same reconciliation is needed here whenever encoder/
    decoder/teacher feature maps don't already share one)."""
    return torch.bmm(a, b.transpose(1, 2))  # (B, C_a, C_b)


@dataclass
class GSMEOutput:
    loss: torch.Tensor
    m_student: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    m_teacher: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def global_style_matching_loss(
    student_enc: torch.Tensor, student_dec: torch.Tensor,
    teacher_enc: torch.Tensor, teacher_dec: torch.Tensor,
    teacher_bottleneck: torch.Tensor,
    theta: float = 1.0,
) -> GSMEOutput:
    """Eq. 1-2. All five inputs are (B, C, H, W, D) feature maps (spatial
    sizes may differ between encoder/decoder/bottleneck; reconciled via
    adaptive average pooling to the smallest common spatial size before
    flattening, since the Gram product requires matching voxel-count on the
    shared axis)."""
    def to_common(*maps: torch.Tensor) -> list[torch.Tensor]:
        # Target is the ACTUAL (h, w, d) spatial shape of whichever map has the fewest voxels, not a
        # cube root derived from voxel count. Bug found and fixed via
        # scripts/run_adamm_feasibility_probe.py at the paper's own non-cubic 160x192x168 resolution:
        # a cube-root-derived target shape doesn't match any real feature map's shape once the input
        # itself isn't cubic, and adaptive_avg_pool3d to a wrong-shaped target either errors or
        # silently distorts the aspect ratio.
        target_shape = min((m.shape[2:] for m in maps), key=lambda s: s.numel())
        out = []
        for m in maps:
            if tuple(m.shape[2:]) != tuple(target_shape):
                m = F.adaptive_avg_pool3d(m, target_shape)
            out.append(_flatten_spatial(m))
        return out

    g_t_enc, g_t_dec, g_t_bn = to_common(teacher_enc, teacher_dec, teacher_bottleneck)
    # The shared anchor is used on the student side of the computation below too (g_s_bn) -- detached
    # here regardless of whether the caller already froze the teacher's parameters elsewhere, as
    # defense in depth (same convention as oncoscope.models.improved.distillation.feature_alignment_loss,
    # which detaches its teacher side even though the teacher is "assumed frozen"). Without this, a
    # caller that passes a requires_grad=True teacher tensor would silently leak gradient into the
    # teacher through the student-side pooling path -- confirmed by this module's own test suite.
    g_s_enc, g_s_dec, g_s_bn = to_common(student_enc, student_dec, teacher_bottleneck.detach())

    def three_grams(enc, dec, anchor):
        m1 = _gram_like(enc, dec)
        m2 = _gram_like(enc, anchor)
        m3 = _gram_like(dec, anchor)
        return m1, m2, m3

    m_teacher = three_grams(g_t_enc, g_t_dec, g_t_bn)
    m_student = three_grams(g_s_enc, g_s_dec, g_s_bn)

    # Eq. 2: theta/(4n^2) * sum_i sum_j (M_ij^f - M_ij^m)^2 -- a mean-squared-difference per matrix
    # (which is what the raw sum-over-n^2-elements divided by n^2 already is), scaled by theta/4 and
    # summed over the 3 matrices. F.mse_loss already computes that per-matrix mean, so theta/4 is the
    # only additional factor needed -- not a separate `n` normalization applied on top of it.
    total = sum(F.mse_loss(s, t.detach()) for s, t in zip(m_student, m_teacher))
    loss = (theta / 4) * total
    return GSMEOutput(loss=loss, m_student=m_student, m_teacher=m_teacher)


class BottleneckDiscriminator(nn.Module):
    """Small classifier over a pooled bottleneck feature map, used for the
    adversarial loss in Eq. 3. Not specified architecturally in the text
    this module was built from beyond "a discriminator D" -- implemented as
    a lightweight 3-layer 3D conv classifier, global-pooled to a scalar
    logit, which is the standard minimal choice for a feature-level GAN
    discriminator."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels // 2, channels // 4, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(max(channels // 4, 1), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # raw logit, (B, 1)


def adversarial_loss(discriminator: BottleneckDiscriminator, f_garm_teacher: torch.Tensor, f_garm_student: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Eq. 3 as a single joint scalar: L_adv = log(1 - D(f_GARM^teacher)) +
    log(D(f_GARM^student)). D's raw output is passed through sigmoid to get
    a (0,1) probability before taking the log; clamped away from exactly
    0/1 to keep the log finite (so this expression is bounded in
    [2*log(eps), 0] ~ [-27.6, 0] for eps=1e-6, not literally unbounded --
    correction from the 2026-12-05 independent audit to this module's own
    earlier docstring, which overstated this as unbounded).

    SUPERSEDED for training as of the same audit (confirmed real bug):
    minimizing this single scalar with ONE optimizer over both the
    discriminator's and the student's parameters is NOT a minimax game --
    the gradient direction is correct for the discriminator (pushes
    D_teacher->1, D_student->0, genuinely separating real from fake) but
    backwards for the student, which gets dragged toward COOPERATING with
    that separation instead of fooling it. Kept here only for the existing
    test suite and as a documented historical artifact -- actual training
    now uses student_fool_discriminator_loss (student-side, separate
    optimizer) and discriminator_separation_loss (discriminator-side,
    separate optimizer) below, via oncoscope.models.adamm.training's
    two-optimizer train_step. Do not call this from new training code."""
    d_teacher = torch.sigmoid(discriminator(f_garm_teacher)).clamp(eps, 1 - eps)
    d_student = torch.sigmoid(discriminator(f_garm_student)).clamp(eps, 1 - eps)
    return (torch.log(1 - d_teacher) + torch.log(d_student)).mean()


def student_fool_discriminator_loss(discriminator: BottleneckDiscriminator, f_garm_student: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Correct, separated student-side adversarial objective (2026-12-05
    independent audit, confirmed real bug, fixed here): the student wants
    the discriminator to mistake its GARM features for the teacher's --
    i.e. maximize D(student) -- implemented as the standard non-saturating
    generator loss -log(D(student)). Minimize this w.r.t. the STUDENT's
    (and GARM's) parameters only; the caller must use an optimizer that
    does not include the discriminator's parameters, or this term would
    also push the discriminator in a direction unrelated to its own
    separation objective."""
    d_student = torch.sigmoid(discriminator(f_garm_student)).clamp(eps, 1 - eps)
    return -torch.log(d_student).mean()


def discriminator_separation_loss(discriminator: BottleneckDiscriminator, f_garm_teacher: torch.Tensor, f_garm_student: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Correct, separated discriminator-side objective: standard binary
    cross-entropy pushing D(teacher) -> 1 ("real") and D(student) -> 0
    ("fake"). Callers that don't want this loss's gradient to reach the
    teacher/student/GARM parameters must pass already-`.detach()`ed
    tensors -- this function itself does not detach, so it stays usable in
    tests against tensors that do carry gradient history."""
    d_teacher = torch.sigmoid(discriminator(f_garm_teacher)).clamp(eps, 1 - eps)
    d_student = torch.sigmoid(discriminator(f_garm_student)).clamp(eps, 1 - eps)
    return -(torch.log(d_teacher) + torch.log(1 - d_student)).mean()


@dataclass
class BBDMLossOutput:
    total: torch.Tensor
    gsme: torch.Tensor
    adversarial: torch.Tensor


def bbdm_loss(
    discriminator: BottleneckDiscriminator,
    student_enc: torch.Tensor, student_dec: torch.Tensor, student_garm: torch.Tensor,
    teacher_enc: torch.Tensor, teacher_dec: torch.Tensor, teacher_bottleneck: torch.Tensor, teacher_garm: torch.Tensor,
    lambda_adv: float = 1.0, theta_gsme: float = 1.0,
) -> BBDMLossOutput:
    """Eq. 4: L_BBDM = lambda * L_adv + theta * L_GSME -- STUDENT-SIDE only.

    Real bug found and fixed (2026-12-05 independent audit, confirmed):
    this used to call the single joint `adversarial_loss`, whose gradient
    is backwards for the student (see that function's updated docstring).
    Now uses `student_fool_discriminator_loss`, the correctly-signed
    student-side term (student tries to fool the discriminator), computed
    against the discriminator's CURRENT weights but not used to train the
    discriminator itself -- the discriminator's own separation objective
    is a separate function (discriminator_separation_loss) trained by a
    separate optimizer in oncoscope.models.adamm.training.train_step, not
    part of this function's returned total."""
    gsme = global_style_matching_loss(student_enc, student_dec, teacher_enc, teacher_dec, teacher_bottleneck, theta=theta_gsme)
    adv = student_fool_discriminator_loss(discriminator, student_garm)
    total = lambda_adv * adv + gsme.loss
    return BBDMLossOutput(total=total, gsme=gsme.loss, adversarial=adv)
