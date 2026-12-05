"""AdaMM: full teacher/student wiring and the joint training objective --
paper Section 3 (intro) + Section 3.4, Eq. 20. Re-implemented from the
paper's description, not copied from the official repo -- see
oncoscope/models/adamm/__init__.py.

Teacher: processes the COMPLETE 4-modality input through a plain
encoder-decoder (no Adapter Bank, no GARM -- Section 3 intro: "The teacher
branch performs high-quality segmentation using complete multi-modal
inputs"). Student: processes a modality-masked input (missing channels
zero-filled) through its OWN encoder-decoder (not weight-shared with the
teacher -- confirmed only for the decoder in the paper's Section 4.2 text,
but no encoder-sharing is described either, so this implementation treats
both as fully independent, matching "independent encoder-decoder
architecture" in Section 3.1's discussion of the student), with its
bottleneck features additionally passed through the Adapter Bank (selected
by the actual missing-modality combination) and GARM before decoding.

LGRM is explicitly stated as shared between both branches ("Both branches
share the LGRM module") -- a single LesionPresenceHead instance is applied
to each branch's own decoder feature.

During inference, only the student branch (plus its Adapter Bank and GARM,
with LGRM gating) is retained -- the teacher, GSME, discriminator, and every
distillation loss are training-only and never touched at inference time
(Section 3's own description of what's retained vs discarded)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from oncoscope.models.adamm.backbone import AdapterBank, Decoder3D, Encoder3D, N_MODALITIES
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator, bbdm_loss
from oncoscope.models.adamm.graph_module import GARM
from oncoscope.models.adamm.lgrm import LesionPresenceHead, lgrm_loss


@dataclass
class AdaMMConfig:
    base_channels: int = 16
    n_graph_nodes: int = 32
    graph_adjacency_threshold: float = 0.8
    out_channels: int = 3  # NET/ED/ET per this module's lesion-type convention (see lgrm.py)
    lambda_adv: float = 1.0
    theta_gsme: float = 1.0
    mse_weight: float = 1.0
    seg_weight: float = 1.0


class AdaMMTeacher(nn.Module):
    """Complete-modality branch: plain encoder-decoder, no adapters, no GARM."""

    def __init__(self, config: AdaMMConfig):
        super().__init__()
        self.encoder = Encoder3D(in_channels=N_MODALITIES, base_channels=config.base_channels)
        self.decoder = Decoder3D(bottleneck_channels=self.encoder.bottleneck_channels, out_channels=config.out_channels)

    def forward(self, x: torch.Tensor) -> dict:
        stages = self.encoder(x)
        logits, u2 = self.decoder(stages[-1], stages)
        return {"stages": stages, "logits": logits, "u2": u2, "bottleneck": stages[-1]}


class AdaMMStudent(nn.Module):
    """Missing-modality branch: encoder -> Adapter Bank (routed by the
    observed modality combination) -> GARM (refines CF against GF) ->
    decoder."""

    def __init__(self, config: AdaMMConfig):
        super().__init__()
        self.encoder = Encoder3D(in_channels=N_MODALITIES, base_channels=config.base_channels)
        self.adapter_bank = AdapterBank(self.encoder.bottleneck_channels)
        self.garm = GARM(self.encoder.bottleneck_channels, n_nodes=config.n_graph_nodes, adjacency_threshold=config.graph_adjacency_threshold)
        self.decoder = Decoder3D(bottleneck_channels=self.encoder.bottleneck_channels, out_channels=config.out_channels)

    def forward(self, x: torch.Tensor, combination_id: int) -> dict:
        stages = self.encoder(x)
        gf = stages[-1]
        cf = self.adapter_bank(gf, combination_id)
        refined = self.garm(gf, cf)
        logits, u2 = self.decoder(refined, stages)
        return {"stages": stages, "logits": logits, "u2": u2, "bottleneck": refined, "gf": gf, "cf": cf}


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Same formula as teacher_training._soft_dice_loss -- duplicated rather
    than imported to avoid a training.py <-> teacher_training.py import
    cycle; kept in sync manually since both are tiny and unlikely to change."""
    prob = torch.sigmoid(logits)
    dims = tuple(range(2, prob.dim()))
    intersection = (prob * target).sum(dim=dims)
    union = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = (2 * intersection + eps) / (union + eps)
    return (1.0 - dice).mean()


@dataclass
class AdaMMJointLossOutput:
    total: torch.Tensor
    mse: torch.Tensor
    bbdm_total: torch.Tensor
    lgrm_total: torch.Tensor
    seg_total: torch.Tensor


def joint_loss(
    teacher_out: dict, student_out: dict,
    lesion_head: LesionPresenceHead,
    discriminator: BottleneckDiscriminator,
    ground_truth: torch.Tensor,
    config: AdaMMConfig,
) -> AdaMMJointLossOutput:
    """Eq. 20: L_joint = L_mse + L_BBDM + L_LGRM, PLUS a direct segmentation
    term on the student's actual deployed output (added 2026-12-05,
    independent audit item 4, confirmed real bug): the paper's own L_mse and
    L_LGRM never put a ground-truth gradient on student_out["logits"] --
    L_mse only distills toward the teacher's (detached) probability map, and
    L_LGRM supervises the LesionPresenceHead's own intermediate `q` volume
    (see lgrm.py's lgrm_loss), a DIFFERENT tensor produced by a DIFFERENT
    head than the decoder's final `logits` that oncoscope/inference/
    adamm_predict.py actually serves at inference time. Without this term,
    the only true ground-truth training signal for the student's deployed
    segmentation output is the LesionPresenceHead's gate, not the decoder
    itself -- the decoder's logits were trained only to imitate the teacher.
    This adds the same BCE + soft-Dice segmentation loss the teacher itself
    uses during its own pretraining (see teacher_training.teacher_train_step)
    directly on sigmoid(student_out["logits"]) vs. ground_truth, weighted by
    config.seg_weight (default 1.0, i.e. equal weight to the other terms)."""
    teacher_prob = torch.sigmoid(teacher_out["logits"])
    student_prob = torch.sigmoid(student_out["logits"])
    l_mse = config.mse_weight * F.mse_loss(student_prob, teacher_prob.detach())

    bbdm_out = bbdm_loss(
        discriminator,
        student_enc=student_out["stages"][2], student_dec=student_out["u2"], student_garm=student_out["bottleneck"],
        teacher_enc=teacher_out["stages"][2], teacher_dec=teacher_out["u2"], teacher_bottleneck=teacher_out["bottleneck"],
        teacher_garm=teacher_out["bottleneck"],
        lambda_adv=config.lambda_adv, theta_gsme=config.theta_gsme,
    )

    q_full, p_hat_full = lesion_head(teacher_out["u2"])
    q_miss, p_hat_miss = lesion_head(student_out["u2"])
    lgrm_out = lgrm_loss(q_full, p_hat_full, q_miss, p_hat_miss, ground_truth)

    seg_bce = F.binary_cross_entropy_with_logits(student_out["logits"], ground_truth)
    seg_dice = _soft_dice_loss(student_out["logits"], ground_truth)
    l_seg = config.seg_weight * (seg_bce + seg_dice)

    total = l_mse + bbdm_out.total + lgrm_out.total + l_seg
    return AdaMMJointLossOutput(total=total, mse=l_mse, bbdm_total=bbdm_out.total, lgrm_total=lgrm_out.total, seg_total=l_seg)
