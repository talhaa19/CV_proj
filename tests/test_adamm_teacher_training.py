"""Bounded CPU correctness tests for teacher pretraining -- synthetic
tensors. Proves the mechanism (not a trained/evaluated teacher)."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.backbone import N_MODALITIES
from oncoscope.models.adamm.lgrm import N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMTeacher
from oncoscope.models.adamm.teacher_training import TeacherPretrainConfig, pretrain_teacher


def _tiny_batch(shape=(16, 16, 16)):
    return {
        "x_complete": torch.randn(1, N_MODALITIES, *shape),
        "ground_truth": (torch.rand(1, N_LESION_TYPES, *shape) > 0.5).float(),
    }


def test_pretrain_teacher_refuses_real_epochs_without_allow_full_run():
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(model_config)
    config = TeacherPretrainConfig(epochs=5, model_config=model_config, max_smoke_epochs=2)
    loader = [_tiny_batch()]
    try:
        pretrain_teacher(teacher, loader, loader, config, run_id="refuse_test")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "allow_full_run" in str(exc)


def test_pretrain_teacher_trains_and_moves_parameters(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(model_config)
    before = [p.clone() for p in teacher.parameters()]
    loader = [_tiny_batch(), _tiny_batch()]
    config = TeacherPretrainConfig(epochs=1, model_config=model_config, checkpoint_dir=tmp_path)
    result = pretrain_teacher(teacher, loader, loader, config, run_id="move_test", allow_full_run=True)
    assert len(result["history"]) == 1
    after = list(teacher.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    assert (tmp_path / "move_test_last.pt").exists()


def test_pretrain_teacher_resumes_at_correct_epoch(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    loader = [_tiny_batch()]
    config = TeacherPretrainConfig(epochs=2, model_config=model_config, checkpoint_dir=tmp_path)
    teacher1 = AdaMMTeacher(model_config)
    pretrain_teacher(teacher1, loader, loader, config, run_id="resume_test", allow_full_run=True)

    config2 = TeacherPretrainConfig(epochs=4, model_config=model_config, checkpoint_dir=tmp_path)
    teacher2 = AdaMMTeacher(model_config)
    result2 = pretrain_teacher(teacher2, loader, loader, config2, run_id="resume_test", allow_full_run=True, resume_from=tmp_path / "resume_test_last.pt")
    assert len(result2["history"]) == 4
    assert [h["epoch"] for h in result2["history"]] == [0, 1, 2, 3]
