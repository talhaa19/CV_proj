"""Training loop for OncoScope baseline models.

This code is complete and exercised by a real forward/backward smoke test
(tests/test_training_pipeline.py) on synthetic tensors -- but it must not be
pointed at real data for a real training budget without that being a
separate, explicit decision. run_training() enforces this: epochs beyond
TrainingConfig.max_smoke_epochs require allow_full_run=True. Designed to run
on Colab GPU; CPU runs here are smoke tests only, not real training.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from monai.metrics import DiceMetric
from monai.utils import set_determinism

from oncoscope.experiment_tracking.registry import ExperimentRow, append_rows, current_git_commit


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class TrainingConfig:
    epochs: int
    learning_rate: float = 1e-4
    amp: bool = True
    seed: int = 123
    patience: int = 20  # early stopping
    checkpoint_dir: Path = Path("data/manifests/checkpoints")
    checkpoint_every: int = 1  # epochs between "last" checkpoint saves
    checkpoint_every_n_steps: int | None = None  # if set, also save mid-epoch every N optimizer steps
    max_smoke_epochs: int = 2  # see run_training()'s guard


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_determinism(seed=seed)


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    return {"available": True, "name": props.name, "total_vram_gb": round(props.total_memory / 1e9, 2)}


def save_checkpoint(
    path: Path, model, optimizer, scheduler, epoch: int, best_metric: float, scaler=None, step: int | None = None,
    extra: dict | None = None,
) -> None:
    """Saves everything needed to resume identically: model, optimizer,
    scheduler, AMP GradScaler, RNG state, and progress markers. `step` lets a
    mid-epoch interval save record exactly how far into the epoch it got.
    `extra` lets a caller (e.g. the distillation loop) attach additional
    resumption state (config, manifest hashes) without changing this
    function's signature again.

    Writes atomically (temp file + os.replace) so a process killed mid-save
    -- the realistic Colab-disconnect scenario this exists for -- never
    leaves a half-written file at `path` that a later resume would load and
    silently corrupt training. os.replace is atomic on both POSIX and
    Windows (unlike os.rename, which POSIX-only guarantees this for)."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "best_metric": best_metric,
        "rng_state": torch.get_rng_state(),
    }
    if extra:
        payload["extra"] = extra
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None, scaler=None) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state"):
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state"):
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if scaler is not None and ckpt.get("scaler_state"):
        scaler.load_state_dict(ckpt["scaler_state"])
    if "rng_state" in ckpt:
        torch.set_rng_state(ckpt["rng_state"])
    return ckpt


def per_region_dice(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """pred/target: (B, 3, ...) in TC, WT, ET channel order, matching
    ConvertToMultiChannelBasedOnBratsClassesd."""
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    scores = metric(pred, target)  # shape (1, num_classes) -- batch dim retained, not squeezed
    names = ["TC", "WT", "ET"]
    return {f"dice_{name}": float(scores[0, i]) for i, name in enumerate(names)}


def train_one_epoch(model, loader, optimizer, loss_fn, device, amp: bool, scaler, vae_weight: float = 0.0, on_step=None) -> dict:
    """`scaler` must be a single GradScaler created once for the whole run
    and passed in here every epoch -- recreating it per epoch would reset its
    adaptive scale factor and is why it is no longer constructed inside this
    function. `on_step(step_index)` is called after each optimizer step, for
    interval checkpointing; it receives no gradients/tensors, only the index."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    start = time.time()
    max_mem = 0

    for step, batch in enumerate(loader):
        images, labels = batch["image"].to(device), batch["label"].to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device.type, enabled=amp):
            output = model(images)
            seg_pred, vae_loss = output if isinstance(output, tuple) else (output, None)
            loss = loss_fn(seg_pred, labels)
            if vae_loss is not None:
                loss = loss + vae_weight * vae_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches += 1
        if device.type == "cuda":
            max_mem = max(max_mem, torch.cuda.max_memory_allocated())
        if on_step is not None:
            on_step(step)

    elapsed = time.time() - start
    return {
        "train_loss": total_loss / max(n_batches, 1),
        "seconds_per_epoch": elapsed,
        "batches_per_second": n_batches / elapsed if elapsed > 0 else 0.0,
        "max_memory_bytes": max_mem,
    }


@torch.no_grad()
def validate(model, loader, device) -> dict:
    model.eval()
    all_scores = []
    for batch in loader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        output = model(images)
        seg_pred, _ = output if isinstance(output, tuple) else (output, None)
        pred_binary = (torch.sigmoid(seg_pred) > 0.5).float()
        all_scores.append(per_region_dice(pred_binary, labels))
    if not all_scores:
        return {"dice_TC": 0.0, "dice_WT": 0.0, "dice_ET": 0.0}
    keys = all_scores[0].keys()
    return {k: float(np.mean([s[k] for s in all_scores])) for k in keys}


def run_training(
    model,
    train_loader,
    val_loader,
    config: TrainingConfig,
    run_id: str,
    config_path: str = "configs/baseline_segresnet.yaml",
    manifest_sha256: str = "unknown",
    allow_full_run: bool = False,
    registry_path: Path | None = None,
    resume_from: Path | None = None,
) -> dict:
    """Full training loop -- guarded so it can't silently run a real budget.

    allow_full_run must be explicitly True to run more than
    config.max_smoke_epochs epochs. This is the enforced M1 -> M2 boundary:
    the loop is complete and tested, but nobody can kick off a real run from
    this function by accident.

    resume_from: if given and the path exists, model/optimizer/scheduler/
    scaler/RNG state are restored from it and training continues at
    epoch+1 -- this is what makes resumption after a Colab runtime
    termination automatic rather than something the caller has to wire up
    by hand each time.
    """
    if config.epochs > config.max_smoke_epochs and not allow_full_run:
        raise RuntimeError(
            f"epochs={config.epochs} exceeds max_smoke_epochs={config.max_smoke_epochs} "
            "and allow_full_run=False. Full training is out of scope until explicitly "
            "authorized -- see oncoscope_gate0/CLAUDE_GATE0.txt and CLAUDE.md."
        )

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp and device.type == "cuda")
    from monai.losses import DiceLoss

    loss_fn = DiceLoss(sigmoid=True, squared_pred=True, to_onehot_y=False, smooth_nr=0, smooth_dr=1e-5)

    best_metric = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    start_epoch = 0

    resume_from = Path(resume_from) if resume_from is not None else None
    if resume_from is not None and resume_from.exists():
        ckpt = load_checkpoint(resume_from, model, optimizer, scheduler, scaler)
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", best_metric)
        print(f"resumed from {resume_from}: continuing at epoch {start_epoch}")

    last_ckpt_path = Path(config.checkpoint_dir) / f"{run_id}_last.pt"

    for epoch in range(start_epoch, config.epochs):
        on_step = None
        if config.checkpoint_every_n_steps:
            def on_step(step_index: int, _epoch=epoch) -> None:
                if (step_index + 1) % config.checkpoint_every_n_steps == 0:
                    save_checkpoint(last_ckpt_path, model, optimizer, scheduler, _epoch, best_metric, scaler, step=step_index)

        train_stats = train_one_epoch(model, train_loader, optimizer, loss_fn, device, config.amp, scaler, on_step=on_step)
        val_stats = validate(model, val_loader, device)
        scheduler.step()

        mean_dice = float(np.mean([val_stats["dice_TC"], val_stats["dice_WT"], val_stats["dice_ET"]]))
        history.append({"epoch": epoch, **train_stats, **val_stats, "mean_dice": mean_dice})

        improved = mean_dice > best_metric
        if improved:
            best_metric = mean_dice
            epochs_without_improvement = 0
            save_checkpoint(Path(config.checkpoint_dir) / f"{run_id}_best.pt", model, optimizer, scheduler, epoch, best_metric, scaler)
        else:
            epochs_without_improvement += 1

        if epoch % config.checkpoint_every == 0:
            save_checkpoint(last_ckpt_path, model, optimizer, scheduler, epoch, best_metric, scaler)

        if epochs_without_improvement >= config.patience:
            break

    last = history[-1] if history else {}
    rows = [
        ExperimentRow(
            run_id=run_id, config_path=config_path, manifest_sha256=manifest_sha256,
            git_commit=current_git_commit(), model_name=model.__class__.__name__,
            split="val", metric_name=k, metric_value=v,
        )
        for k, v in last.items() if k.startswith("dice_") or k == "mean_dice"
    ]
    if rows:
        if registry_path is not None:
            append_rows(rows, path=registry_path)
        else:
            append_rows(rows)

    return {"history": history, "best_metric": best_metric, "gpu_info": gpu_info()}
