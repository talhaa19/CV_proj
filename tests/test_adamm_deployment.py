"""Correctness tests for AdaMM deployment-checkpoint export. Uses real
training checkpoints produced by a tiny synthetic run (same pattern as
tests/test_adamm_training.py), not the real in-progress training run --
proves the export mechanism, not a trained model's quality."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator
from oncoscope.models.adamm.deployment import export_student_deployment_state_dicts, export_teacher_deployment_state_dict
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher
from oncoscope.models.adamm.teacher_training import TeacherPretrainConfig, pretrain_teacher
from oncoscope.models.adamm.training import AdaMMTrainableBundle, AdaMMTrainingConfig, run_adamm_training


def _tiny_batch_teacher(shape=(16, 16, 16)):
    return {"x_complete": torch.randn(1, N_MODALITIES, *shape), "ground_truth": (torch.rand(1, N_LESION_TYPES, *shape) > 0.5).float()}


def _tiny_batch_student(shape=(16, 16, 16)):
    x = torch.randn(1, N_MODALITIES, *shape)
    x_missing = x.clone()
    x_missing[:, 0] = 0.0
    return {"x_complete": x, "x_missing": x_missing, "combination_id": modality_mask_to_combination_id([False, True, True, True]), "ground_truth": (torch.rand(1, N_LESION_TYPES, *shape) > 0.5).float()}


def test_export_teacher_deployment_round_trip(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(model_config)
    config = TeacherPretrainConfig(epochs=1, model_config=model_config, checkpoint_dir=tmp_path)
    loader = [_tiny_batch_teacher()]
    pretrain_teacher(teacher, loader, loader, config, run_id="export_teacher_test", allow_full_run=True)

    out_path = export_teacher_deployment_state_dict(tmp_path / "export_teacher_test_last.pt", tmp_path / "deploy_teacher.pt", model_config)
    assert out_path.exists()

    probe = AdaMMTeacher(model_config)
    result = probe.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for name, p in probe.named_parameters():
        assert torch.equal(p, teacher.state_dict()[name]), f"parameter {name} changed across export/import"
    probe.eval()
    with torch.no_grad():
        out = probe(torch.randn(1, N_MODALITIES, 16, 16, 16))
    assert out["logits"].shape == (1, N_LESION_TYPES, 16, 16, 16)


def test_export_student_deployment_round_trip(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(model_config)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    student = AdaMMStudent(model_config)
    lesion_channels = teacher.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)
    bundle = AdaMMTrainableBundle(student, lesion_head, discriminator)

    config = AdaMMTrainingConfig(epochs=1, model_config=model_config, checkpoint_dir=tmp_path)
    loader = [_tiny_batch_student()]
    run_adamm_training(teacher, bundle, loader, loader, config, run_id="export_student_test", allow_full_run=True)

    student_path, lesion_path = export_student_deployment_state_dicts(
        tmp_path / "export_student_test_last.pt", tmp_path / "deploy_student.pt", tmp_path / "deploy_lesion_head.pt", model_config,
    )
    assert student_path.exists() and lesion_path.exists()

    student_probe = AdaMMStudent(model_config)
    student_result = student_probe.load_state_dict(torch.load(student_path, map_location="cpu", weights_only=True), strict=True)
    assert not student_result.missing_keys and not student_result.unexpected_keys
    for name, p in student_probe.named_parameters():
        assert torch.equal(p, bundle.student.state_dict()[name])

    lesion_probe = LesionPresenceHead(in_channels=lesion_channels)
    lesion_result = lesion_probe.load_state_dict(torch.load(lesion_path, map_location="cpu", weights_only=True), strict=True)
    assert not lesion_result.missing_keys and not lesion_result.unexpected_keys

    student_probe.eval()
    with torch.no_grad():
        out = student_probe(torch.randn(1, N_MODALITIES, 16, 16, 16), modality_mask_to_combination_id([False, True, True, True]))
    assert out["logits"].shape == (1, N_LESION_TYPES, 16, 16, 16)


def test_export_rejects_incompatible_checkpoint(tmp_path):
    bogus_path = tmp_path / "bogus.pt"
    torch.save({"model_state": {"not.a.real.key": torch.zeros(1)}}, bogus_path)
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    try:
        export_teacher_deployment_state_dict(bogus_path, tmp_path / "out.pt", model_config)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
