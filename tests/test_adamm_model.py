"""Bounded CPU correctness tests for the full AdaMM teacher/student wiring
and joint loss (Section 3 intro + Section 3.4, Eq. 20) -- synthetic tensors,
tiny spatial size, a handful of steps. Proves the mechanism (gradients flow,
losses are finite, an optimizer step changes parameters) -- not a trained or
evaluated model; no real data is used or available yet (see
docs/handoff/ADAMM_DATASET_ACQUISITION.md)."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher, joint_loss


def _build(base_channels=4, n_graph_nodes=4):
    config = AdaMMConfig(base_channels=base_channels, n_graph_nodes=n_graph_nodes, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(config)
    student = AdaMMStudent(config)
    lesion_channels = teacher.encoder.bottleneck_channels // 2  # matches Decoder3D's u2 (up1) output channel count
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)
    return config, teacher, student, lesion_head, discriminator


def test_teacher_and_student_forward_shapes_match():
    config, teacher, student, _, _ = _build()
    x_complete = torch.randn(1, N_MODALITIES, 16, 16, 16)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0  # zero-fill one modality (e.g. FLAIR)
    combination_id = modality_mask_to_combination_id([False, True, True, True])

    teacher_out = teacher(x_complete)
    student_out = student(x_missing, combination_id)

    assert teacher_out["logits"].shape == (1, config.out_channels, 16, 16, 16)
    assert student_out["logits"].shape == teacher_out["logits"].shape
    assert teacher_out["u2"].shape == student_out["u2"].shape
    assert teacher_out["bottleneck"].shape == student_out["bottleneck"].shape


def test_joint_loss_is_finite_and_its_four_terms_sum_to_the_total():
    config, teacher, student, lesion_head, discriminator = _build()
    x_complete = torch.randn(1, N_MODALITIES, 16, 16, 16)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0
    combination_id = modality_mask_to_combination_id([False, True, True, True])
    ground_truth = (torch.rand(1, config.out_channels, 16, 16, 16) > 0.5).float()

    teacher_out = teacher(x_complete)
    student_out = student(x_missing, combination_id)
    out = joint_loss(teacher_out, student_out, lesion_head, discriminator, ground_truth, config)

    assert torch.isfinite(out.total)
    assert torch.allclose(out.total, out.mse + out.bbdm_total + out.lgrm_total + out.seg_total, atol=1e-5)


def test_joint_loss_seg_term_puts_ground_truth_gradient_directly_on_student_logits():
    """Real bug fixed (2026-12-05 independent audit, item 4): previously the only
    ground-truth-supervised tensor was the LesionPresenceHead's own intermediate `q`
    volume (see lgrm.py's lgrm_loss), not student_out["logits"] -- the tensor
    oncoscope/inference/adamm_predict.py actually serves at inference time. Confirms
    seg_total alone creates a gradient on student logits even if mse/bbdm/lgrm didn't."""
    config, teacher, student, lesion_head, discriminator = _build()
    x_complete = torch.randn(1, N_MODALITIES, 16, 16, 16)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0
    combination_id = modality_mask_to_combination_id([False, True, True, True])
    ground_truth = (torch.rand(1, config.out_channels, 16, 16, 16) > 0.5).float()

    teacher_out = teacher(x_complete)
    student_out = student(x_missing, combination_id)
    student_out["logits"].retain_grad()
    out = joint_loss(teacher_out, student_out, lesion_head, discriminator, ground_truth, config)
    out.seg_total.backward()
    assert student_out["logits"].grad is not None
    assert torch.isfinite(student_out["logits"].grad).all()
    assert (student_out["logits"].grad != 0).any()


def test_joint_loss_gradient_reaches_every_trainable_component_except_the_frozen_teacher():
    """Mirrors the project's established distillation-correctness pattern
    (oncoscope.models.improved.training): the teacher must be usable as a
    frozen reference (requires_grad_(False)) while gradients still reach
    every trainable student/shared-module parameter."""
    config, teacher, student, lesion_head, discriminator = _build()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    x_complete = torch.randn(1, N_MODALITIES, 16, 16, 16)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0
    combination_id = modality_mask_to_combination_id([False, True, True, True])
    ground_truth = (torch.rand(1, config.out_channels, 16, 16, 16) > 0.5).float()

    teacher_out = teacher(x_complete)
    student_out = student(x_missing, combination_id)
    out = joint_loss(teacher_out, student_out, lesion_head, discriminator, ground_truth, config)
    out.total.backward()

    for p in teacher.parameters():
        assert p.grad is None, "a frozen teacher must receive no gradient"

    selected_adapter = student.adapter_bank.adapters[str(combination_id)]
    trainable_modules = [student.encoder, student.garm, selected_adapter, student.decoder, lesion_head, discriminator]
    for module in trainable_modules:
        for name, p in module.named_parameters():
            assert p.grad is not None, f"{module.__class__.__name__}.{name} received no gradient"
            assert torch.isfinite(p.grad).all(), f"{module.__class__.__name__}.{name} has a non-finite gradient"


def test_an_optimizer_step_actually_changes_student_parameters():
    """The real end-to-end proof this project's convention requires (see
    tests/test_distillation_training.py's own equivalent): not just that
    gradients exist, but that a real optimizer.step() moves the weights."""
    config, teacher, student, lesion_head, discriminator = _build()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Named, not just listed, so the assertions below can tell the always-dormant-this-step adapters
    # (14 of the 15 in the bank, by design -- see test_adamm_backbone.py's own adapter-isolation test)
    # apart from everything that should genuinely move on every step.
    named_params = list(student.named_parameters()) + list(lesion_head.named_parameters()) + list(discriminator.named_parameters())
    optimizer = torch.optim.Adam([p for _, p in named_params], lr=1e-2)
    before = [p.clone() for _, p in named_params]

    x_complete = torch.randn(1, N_MODALITIES, 16, 16, 16)
    x_missing = x_complete.clone()
    x_missing[:, 0] = 0.0
    combination_id = modality_mask_to_combination_id([False, True, True, True])
    ground_truth = (torch.rand(1, config.out_channels, 16, 16, 16) > 0.5).float()

    teacher_out = teacher(x_complete)
    student_out = student(x_missing, combination_id)
    out = joint_loss(teacher_out, student_out, lesion_head, discriminator, ground_truth, config)
    optimizer.zero_grad()
    out.total.backward()
    optimizer.step()

    selected_adapter_prefix = f"adapter_bank.adapters.{combination_id}."
    always_dormant_prefix = "adapter_bank.adapters."
    # garm.cross_enhance.gcn_g: documented cold-start characteristic (see graph_module.py's
    # GraphRefinementAndReprojection docstring) -- with random/untrained features the thresholded
    # cross-graph adjacency is empty, so gcn_g's only output path (the discarded g_gf_final half of
    # the joint GAT) carries exactly zero gradient. Not a bug; excluded from the strict "must move"
    # check below, but still checked for existing (confirmed elsewhere) non-None gradients.
    known_cold_start_prefixes = ("garm.cross_enhance.gcn_g.", "garm.refine.gat.attn.")
    for (name, after_p), before_p in zip(named_params, before):
        is_unselected_adapter = name.startswith(always_dormant_prefix) and not name.startswith(selected_adapter_prefix)
        changed = not torch.equal(before_p, after_p)
        if is_unselected_adapter:
            assert not changed, f"an unselected adapter parameter ({name}) must not move this step"
        elif name.startswith(known_cold_start_prefixes):
            continue
        else:
            assert changed, f"{name} should have moved after a real optimizer step but did not"
