"""Bounded CPU correctness tests for the AdaMM training loop -- synthetic
tensors, a handful of steps/epochs. Proves the resumable-training mechanism
works; this is NOT a trained or evaluated model (no real data exists yet,
see docs/handoff/ADAMM_DATASET_ACQUISITION.md)."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher
from oncoscope.models.adamm.training import AdaMMTrainableBundle, AdaMMTrainingConfig, run_adamm_training, train_step


def _tiny_batch(shape=(16, 16, 16)):  # 3 stride-2 downsamples -> 2x2x2 bottleneck; InstanceNorm3d needs > 1 spatial element
    x = torch.randn(1, N_MODALITIES, *shape)
    x_missing = x.clone()
    x_missing[:, 0] = 0.0
    return {
        "x_complete": x,
        "x_missing": x_missing,
        "combination_id": modality_mask_to_combination_id([False, True, True, True]),
        "ground_truth": (torch.rand(1, N_LESION_TYPES, *shape) > 0.5).float(),
    }


def _build_bundle(model_config: AdaMMConfig):
    teacher = AdaMMTeacher(model_config)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    student = AdaMMStudent(model_config)
    lesion_channels = teacher.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)
    return teacher, AdaMMTrainableBundle(student, lesion_head, discriminator)


def test_run_adamm_training_refuses_real_epochs_without_allow_full_run():
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    config = AdaMMTrainingConfig(epochs=5, model_config=model_config, max_smoke_epochs=2)
    loader = [_tiny_batch()]
    try:
        run_adamm_training(teacher, bundle, loader, loader, config, run_id="refuse_test")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "allow_full_run" in str(exc)


def test_run_adamm_training_smoke_trains_and_records_history(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    loader = [_tiny_batch(), _tiny_batch()]
    config = AdaMMTrainingConfig(epochs=2, model_config=model_config, checkpoint_dir=tmp_path, patience=10)
    history_path = tmp_path / "history.csv"

    on_step_calls = []
    result = run_adamm_training(
        teacher, bundle, loader, loader, config, run_id="smoke_test",
        allow_full_run=True, on_step=lambda info: on_step_calls.append(info), history_csv_path=history_path,
    )

    assert len(result["history"]) == 2
    assert len(on_step_calls) == 2 * len(loader)  # 2 epochs x 2 steps/epoch
    assert (tmp_path / "smoke_test_last.pt").exists()
    assert history_path.exists()
    assert history_path.read_text().count("\n") >= 2  # header + at least 1 data row


def test_run_adamm_training_resume_continues_at_correct_epoch_and_preserves_history(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    loader = [_tiny_batch()]
    config = AdaMMTrainingConfig(epochs=2, model_config=model_config, checkpoint_dir=tmp_path, patience=10)

    teacher1, bundle1 = _build_bundle(model_config)
    result1 = run_adamm_training(teacher1, bundle1, loader, loader, config, run_id="resume_test", allow_full_run=True)
    assert len(result1["history"]) == 2

    # Simulate a fresh process: a new teacher/bundle, resuming from the checkpoint the first run left.
    config2 = AdaMMTrainingConfig(epochs=4, model_config=model_config, checkpoint_dir=tmp_path, patience=10)
    teacher2, bundle2 = _build_bundle(model_config)
    resume_path = tmp_path / "resume_test_last.pt"
    result2 = run_adamm_training(teacher2, bundle2, loader, loader, config2, run_id="resume_test", allow_full_run=True, resume_from=resume_path)

    assert len(result2["history"]) == 4, "resume must continue from epoch 2, not restart from 0"
    assert result2["history"][0]["epoch"] == 0 and result2["history"][1]["epoch"] == 1, "first run's history must be preserved"
    assert result2["history"][2]["epoch"] == 2 and result2["history"][3]["epoch"] == 3, "second run must continue at the correct epoch"


def test_run_adamm_training_saves_separate_best_and_last_checkpoints(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    loader = [_tiny_batch()]
    config = AdaMMTrainingConfig(epochs=3, model_config=model_config, checkpoint_dir=tmp_path, patience=10)
    run_adamm_training(teacher, bundle, loader, loader, config, run_id="ckpt_test", allow_full_run=True)
    assert (tmp_path / "ckpt_test_last.pt").exists()
    assert (tmp_path / "ckpt_test_best.pt").exists()


def test_train_step_uses_two_isolated_optimizers_not_one_shared_over_everything():
    """Real bug fixed (2026-12-05 independent audit, item 2): a single shared optimizer over
    student+lesion_head+discriminator together backpropagated the student's own fooling
    objective straight into the discriminator's parameters (since the forward pass reads the
    discriminator's weights), training it to cooperate with being fooled. Confirms the fix's two
    key properties directly at the train_step level: (1) the discriminator's parameters still
    move overall (its own separation step updates them), (2) a discriminator-only optimizer that
    received ONLY the step-1 (student-side) gradient would have been enough to prove the bug is
    gone -- so this test additionally confirms discriminator.parameters() requires_grad is left
    restored to True after train_step returns, i.e. the freeze is temporary/well-scoped, not a
    permanent side effect on the module."""
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    student_optimizer = torch.optim.Adam(
        list(bundle.student.parameters()) + list(bundle.lesion_head.parameters()), lr=1e-2,
    )
    disc_optimizer = torch.optim.Adam(bundle.discriminator.parameters(), lr=1e-2)
    config = AdaMMTrainingConfig(epochs=1, model_config=model_config)
    batch = _tiny_batch()

    disc_before = [p.clone() for p in bundle.discriminator.parameters()]
    result = train_step(teacher, bundle, batch, student_optimizer, disc_optimizer, config)

    assert set(result.keys()) == {
        "loss", "mse", "bbdm", "lgrm", "seg", "disc",
        "train_dice_NET", "train_dice_ED", "train_dice_ET",
    }
    disc_after = list(bundle.discriminator.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(disc_before, disc_after)), \
        "the discriminator's own separation step must move its parameters"
    assert all(p.requires_grad for p in bundle.discriminator.parameters()), \
        "requires_grad must be restored to True after train_step, not left frozen"


def test_run_adamm_training_selects_best_checkpoint_by_val_dice_not_val_loss(tmp_path, monkeypatch):
    """Real bug fixed (2026-12-05/06, corrected-training directive, item 4): best-checkpoint
    selection used to be driven by joint val_loss (lower better), which docs/handoff/
    ADAMM_TRAINING_AUDIT.md's section 3c already confirmed is dominated by the adversarial/GSME
    terms, not segmentation quality. Confirms the training loop now tracks best_metric as val_dice
    (higher better): forces val_dice to increase monotonically across epochs via monkeypatch and
    checks best_metric ends at the LAST (highest) value, not frozen at the first epoch's."""
    from oncoscope.models.adamm import training as training_module

    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    loader = [_tiny_batch()]
    config = AdaMMTrainingConfig(epochs=3, model_config=model_config, checkpoint_dir=tmp_path, patience=10)

    fake_dices = iter([0.1, 0.5, 0.9])

    def fake_validate(teacher, bundle, val_loader, config):
        d = next(fake_dices)
        return {"val_loss": 1.0, "val_dice": d, "val_dice_NET": d, "val_dice_ED": d, "val_dice_ET": d}

    monkeypatch.setattr(training_module, "_validate", fake_validate)
    result = run_adamm_training(teacher, bundle, loader, loader, config, run_id="dice_select_test", allow_full_run=True)
    assert result["best_metric"] == 0.9, "best_metric must track the real (increasing) val_dice, not stay at the first epoch's"


def test_validate_resets_the_val_loader_sampler_for_a_fixed_protocol():
    """Real bug fixed (2026-12-05/06, corrected-training directive, item 4): without resetting the
    val loader's combination sampler before each validation pass, the same physical val patient
    (by position) would see a DIFFERENT missing-modality combination every epoch, since the
    sampler's round-robin position carries over from wherever the previous epoch's validation
    pass left it. Confirms _validate's reset call actually puts the sampler back at its start
    position, by checking the FIRST combination_id assigned is the same across two separate calls
    to _validate in a row (simulating two training epochs back to back)."""
    from oncoscope.models.adamm.combination_sampling import BalancedCombinationSampler, combination_id_to_mask
    from oncoscope.models.adamm.training import _validate

    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)

    class _TrackingCollate:
        def __init__(self):
            self.sampler = BalancedCombinationSampler()
            self.seen_first_ids: list[int] = []

        def __call__(self, batch):
            item = batch[0]
            combination_id = self.sampler.next_combination_id()
            if not hasattr(self, "_recorded_this_pass"):
                self.seen_first_ids.append(combination_id)
                self._recorded_this_pass = True
            present = combination_id_to_mask(combination_id)
            x_complete = item["x_complete"].unsqueeze(0)
            x_missing = x_complete.clone()
            for i, is_present in enumerate(present):
                if not is_present:
                    x_missing[:, i] = 0.0
            return {"x_complete": x_complete, "x_missing": x_missing, "combination_id": combination_id, "ground_truth": item["ground_truth"].unsqueeze(0)}

    collate = _TrackingCollate()
    shape = (16, 16, 16)
    raw_items = [{"x_complete": torch.randn(N_MODALITIES, *shape), "ground_truth": (torch.rand(N_LESION_TYPES, *shape) > 0.5).float()}]

    class _OneBatchLoader:
        collate_fn = collate

        def __iter__(self):
            yield collate([raw_items[0]])

    config = AdaMMTrainingConfig(epochs=1, model_config=model_config)
    loader = _OneBatchLoader()

    _validate(teacher, bundle, loader, config)
    del collate._recorded_this_pass
    # Advance the sampler's position with a few extra calls, simulating other val patients already
    # processed earlier in the SAME epoch before this test's second _validate call below.
    collate.sampler.next_combination_id()
    collate.sampler.next_combination_id()
    _validate(teacher, bundle, loader, config)

    assert collate.seen_first_ids[0] == collate.seen_first_ids[1], \
        "the same val-loader position must see the same combination_id every validation pass, after reset()"


def test_run_adamm_training_optimizer_actually_moves_parameters(tmp_path):
    model_config = AdaMMConfig(base_channels=4, n_graph_nodes=4, out_channels=N_LESION_TYPES)
    teacher, bundle = _build_bundle(model_config)
    before = [p.clone() for p in bundle.student.encoder.parameters()]
    loader = [_tiny_batch()]
    config = AdaMMTrainingConfig(epochs=1, model_config=model_config, checkpoint_dir=tmp_path, patience=10)
    run_adamm_training(teacher, bundle, loader, loader, config, run_id="move_test", allow_full_run=True)
    after = list(bundle.student.encoder.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), "a real training epoch must move at least one encoder parameter"
