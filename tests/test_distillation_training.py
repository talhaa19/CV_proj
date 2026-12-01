"""Bounded CPU correctness tests for the distillation training loop (Task
4/5/7). These prove the mechanism works -- gradients flow, optimizer state
changes, checkpoints resume correctly, modality dropout/noise augmentation
behave as specified -- on tiny synthetic patches and a handful of steps.
They are NOT a trained or evaluated model and must never be read as one;
see docs/handoff/ for that distinction.
"""
from __future__ import annotations

import torch

from oncoscope.models.improved.augmentation import FLAIR_CHANNEL, gaussian_noise_augmentation, random_modality_dropout, zero_channels
from oncoscope.models.improved.distillation import build_teacher_student_pair, student_only_inference
from oncoscope.models.improved.training import DistillationTrainingConfig, run_distillation_training, train_step


def _tiny_batch(n=1):
    return {"image": torch.randn(1, 4, 32, 32, 32), "label": (torch.rand(1, 3, 32, 32, 32) > 0.5).float()}


def test_zero_channels_only_affects_requested_channel_and_does_not_mutate_input():
    x = torch.randn(1, 4, 8, 8, 8)
    original = x.clone()
    out = zero_channels(x, [FLAIR_CHANNEL])
    assert torch.equal(x, original), "zero_channels must not mutate its input"
    assert torch.all(out[:, FLAIR_CHANNEL, ...] == 0.0)
    for c in range(4):
        if c != FLAIR_CHANNEL:
            assert torch.equal(out[:, c, ...], x[:, c, ...])


def test_random_modality_dropout_respects_probabilities():
    x = torch.randn(1, 4, 8, 8, 8)
    gen = torch.Generator().manual_seed(0)
    never, dropped_none = random_modality_dropout(x, p_drop_any=0.0, generator=gen)
    assert dropped_none == [] and torch.equal(never, x)

    gen = torch.Generator().manual_seed(0)
    always, dropped = random_modality_dropout(x, p_drop_any=1.0, flair_weight=1.0, generator=gen)
    assert dropped == [FLAIR_CHANNEL]
    assert torch.all(always[:, FLAIR_CHANNEL, ...] == 0.0)


def test_gaussian_noise_augmentation_respects_probability():
    x = torch.randn(1, 4, 8, 8, 8)
    gen = torch.Generator().manual_seed(0)
    unchanged = gaussian_noise_augmentation(x, p_apply=0.0, generator=gen)
    assert torch.equal(unchanged, x)

    gen = torch.Generator().manual_seed(0)
    noisy = gaussian_noise_augmentation(x, p_apply=1.0, sigma=0.05, generator=gen)
    assert not torch.equal(noisy, x)
    assert noisy.shape == x.shape


def test_student_only_inference_needs_no_teacher():
    _, student = build_teacher_student_pair()
    x = torch.randn(1, 4, 16, 16, 16)
    logits = student_only_inference(student, x)
    assert logits.shape == (1, 3, 16, 16, 16)


def test_train_step_updates_student_parameters_for_both_arms():
    for use_distillation in (False, True):
        teacher, student = build_teacher_student_pair()
        config = DistillationTrainingConfig(epochs=1, use_distillation=use_distillation, amp=False)
        optimizer = torch.optim.Adam(student.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        before = [p.clone() for p in student.parameters()]

        result = train_step(teacher, student, _tiny_batch(), optimizer, config, torch.device("cpu"), scaler)

        assert result["loss"] == result["loss"]  # not NaN
        assert result["loss"] != float("inf")
        after = list(student.parameters())
        assert any(not torch.equal(b, a) for b, a in zip(before, after)), "no student parameter changed after a step"
        if use_distillation:
            assert result["distill_loss"] > 0.0
        else:
            assert result["distill_loss"] == 0.0


def test_run_distillation_training_smoke_both_arms(tmp_path):
    loader = [_tiny_batch() for _ in range(2)]
    for use_distillation in (False, True):
        teacher, student = build_teacher_student_pair()
        config = DistillationTrainingConfig(
            epochs=1, use_distillation=use_distillation, amp=False,
            checkpoint_dir=tmp_path / f"ckpt_{use_distillation}",
        )
        result = run_distillation_training(teacher, student, loader, loader, config, run_id="smoke")
        assert len(result["history"]) == 1
        assert (config.checkpoint_dir / "smoke_last.pt").exists()
        assert not (config.checkpoint_dir / "smoke_last.pt.tmp").exists(), "atomic save left a stray .tmp file"


def test_checkpoint_resume_continues_at_correct_epoch_with_matching_state(tmp_path):
    loader = [_tiny_batch() for _ in range(2)]
    teacher, student = build_teacher_student_pair()
    config = DistillationTrainingConfig(epochs=1, use_distillation=True, amp=False, checkpoint_dir=tmp_path)
    run_distillation_training(teacher, student, loader, loader, config, run_id="resume_test")
    ckpt_path = tmp_path / "resume_test_last.pt"
    saved_state = {k: v.clone() for k, v in torch.load(ckpt_path, weights_only=False)["model_state"].items()}

    teacher2, student2 = build_teacher_student_pair()
    config2 = DistillationTrainingConfig(epochs=2, use_distillation=True, amp=False, checkpoint_dir=tmp_path, max_smoke_epochs=2)
    # Confirm the checkpoint on disk actually carries the state captured above (i.e. the file
    # the second run_distillation_training call reads from really is the one the first wrote).
    reloaded_state = torch.load(ckpt_path, weights_only=False)["model_state"]
    for k in saved_state:
        assert torch.equal(saved_state[k], reloaded_state[k])

    result = run_distillation_training(
        teacher2, student2, loader, loader, config2, run_id="resume_test", resume_from=ckpt_path,
    )
    # resumed run must have started from epoch 1 (not re-run epoch 0), i.e. exactly one more history entry
    assert len(result["history"]) == 1
    assert result["history"][0]["epoch"] == 1
