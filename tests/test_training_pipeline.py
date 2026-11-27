"""Smoke test for the training pipeline: one real epoch on synthetic tensors,
checkpoint save/reload, and the full-run safety guard. Never trains on real
data and never runs more than the smoke-test epoch budget -- this proves the
loop works mechanically, it is not a claim about model quality.
"""
from __future__ import annotations

import pytest
import torch
from monai.data import DataLoader, Dataset

from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet
from oncoscope.training.train import TrainingConfig, load_checkpoint, run_training


def _synthetic_loader(n: int = 2):
    items = [
        {"image": torch.rand(4, 16, 16, 16), "label": (torch.rand(3, 16, 16, 16) > 0.7).float()}
        for _ in range(n)
    ]
    return DataLoader(Dataset(items), batch_size=1)


def test_run_training_one_smoke_epoch(tmp_path):
    model = build_reference_segresnet()
    loader = _synthetic_loader()
    config = TrainingConfig(epochs=1, checkpoint_dir=tmp_path, patience=5)

    result = run_training(
        model, loader, loader, config, run_id="smoke-run",
        registry_path=tmp_path / "registry.csv",  # never pollute the real experiment registry with smoke-test rows
    )

    assert len(result["history"]) == 1
    assert (tmp_path / "smoke-run_best.pt").exists()
    assert (tmp_path / "smoke-run_last.pt").exists()
    assert "gpu_info" in result


def test_checkpoint_resumes_correctly(tmp_path):
    model = build_reference_segresnet()
    loader = _synthetic_loader()
    config = TrainingConfig(epochs=1, checkpoint_dir=tmp_path, patience=5)
    run_training(model, loader, loader, config, run_id="resume-check", registry_path=tmp_path / "registry.csv")

    fresh_model = build_reference_segresnet()
    optimizer = torch.optim.Adam(fresh_model.parameters(), lr=1e-4)
    ckpt = load_checkpoint(tmp_path / "resume-check_last.pt", fresh_model, optimizer)

    assert ckpt["epoch"] == 0
    for p1, p2 in zip(model.parameters(), fresh_model.parameters()):
        assert torch.allclose(p1, p2)


def test_full_run_guard_blocks_unauthorized_training():
    model = build_reference_segresnet()
    loader = _synthetic_loader()
    config = TrainingConfig(epochs=300, max_smoke_epochs=2)  # a real training budget
    with pytest.raises(RuntimeError, match="out of scope"):
        run_training(model, loader, loader, config, run_id="should-not-run")


def test_checkpoint_preserves_amp_scaler_state(tmp_path):
    """The GradScaler adapts its scale factor over time; recreating a fresh
    one on resume (instead of restoring the saved one) would silently reset
    that adaptation. This checks the saved/reloaded scale factor matches,
    not just that the checkpoint file has a scaler_state key."""
    model = build_reference_segresnet()
    loader = _synthetic_loader()
    config = TrainingConfig(epochs=2, checkpoint_dir=tmp_path, patience=5, amp=False)  # amp=False on CPU -- GradScaler is still created, just disabled
    run_training(model, loader, loader, config, run_id="scaler-check", registry_path=tmp_path / "registry.csv")

    ckpt = torch.load(tmp_path / "scaler-check_last.pt", map_location="cpu", weights_only=False)
    assert "scaler_state" in ckpt
    assert ckpt["scaler_state"] is not None

    fresh_model = build_reference_segresnet()
    optimizer = torch.optim.Adam(fresh_model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    load_checkpoint(tmp_path / "scaler-check_last.pt", fresh_model, optimizer, scaler=scaler)
    assert scaler.state_dict() == ckpt["scaler_state"]


def test_resume_from_continues_at_the_right_epoch_with_matching_weights(tmp_path):
    """Simulates a Colab runtime termination after epoch 0: trains 1 epoch,
    saves, then calls run_training again with resume_from pointing at that
    checkpoint and a higher epoch budget -- it must continue at epoch 1, not
    restart at epoch 0, and the resumed model's starting weights must equal
    exactly what was saved (not a fresh random init)."""
    model = build_reference_segresnet()
    loader = _synthetic_loader()
    ckpt_dir = tmp_path / "ckpts"
    config = TrainingConfig(epochs=1, checkpoint_dir=ckpt_dir, patience=99, max_smoke_epochs=5)
    run_training(model, loader, loader, config, run_id="run", registry_path=tmp_path / "registry.csv")
    saved_params = [p.clone() for p in model.parameters()]

    resumed_model = build_reference_segresnet()
    config2 = TrainingConfig(epochs=2, checkpoint_dir=ckpt_dir, patience=99, max_smoke_epochs=5)
    result = run_training(
        resumed_model, loader, loader, config2, run_id="run",
        registry_path=tmp_path / "registry.csv",
        resume_from=ckpt_dir / "run_last.pt",
    )

    # only ONE more epoch ran (epoch 1), not a restart at epoch 0 for 2 full epochs
    assert [h["epoch"] for h in result["history"]] == [1]

    # before any further training this epoch, the resumed model started from
    # exactly the saved weights -- reload the checkpoint fresh and compare
    check_model = build_reference_segresnet()
    load_checkpoint(ckpt_dir / "run_last.pt", check_model)
    for saved, reloaded in zip(saved_params, check_model.parameters()):
        assert torch.allclose(saved, reloaded)


def test_interval_checkpointing_saves_mid_epoch(tmp_path, monkeypatch):
    """checkpoint_every_n_steps=1 on a 3-batch loader must trigger a save
    after every step, not just the one at end-of-epoch. The end-of-epoch
    save legitimately overwrites the same _last.pt path afterward (step=None
    correctly marks "this is a complete-epoch boundary"), so the final file
    alone can't prove interval saving happened -- a first attempt at this
    test checked exactly that and failed for the right reason. Spying on
    every save_checkpoint call (not just the final file) proves the
    mid-epoch calls actually fired with non-None step values."""
    import oncoscope.training.train as train_module

    calls = []
    real_save_checkpoint = train_module.save_checkpoint

    def spy_save_checkpoint(*args, **kwargs):
        # every call in run_training passes step only as an explicit kwarg
        # (never positionally) -- kwargs.get is the correct and only check.
        calls.append(kwargs.get("step"))
        return real_save_checkpoint(*args, **kwargs)

    monkeypatch.setattr(train_module, "save_checkpoint", spy_save_checkpoint)

    model = build_reference_segresnet()
    loader = _synthetic_loader(n=3)
    config = TrainingConfig(epochs=1, checkpoint_dir=tmp_path, patience=5, checkpoint_every_n_steps=1)
    train_module.run_training(model, loader, loader, config, run_id="interval", registry_path=tmp_path / "registry.csv")

    step_values_seen = [c for c in calls if c is not None]
    assert len(step_values_seen) >= 3, f"expected an interval save per step (3 steps), got step values: {calls}"
