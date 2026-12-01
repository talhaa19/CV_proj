"""Resumable training loop for the missing-modality distillation student
(Task 4/5/7 of the GPU-package directive). Deliberately reuses
oncoscope.training.train's save_checkpoint/load_checkpoint (atomic writes,
full optimizer/scheduler/scaler/RNG state) and per_region_dice rather than
re-implementing resumption machinery -- see that module for the mechanism.

Three experimental arms (Task 5), run by calling this with different flags,
sharing init weights/seed/data so the only difference is the loss term:
  A. baseline       -- the unmodified pretrained checkpoint, no training here.
  B. control student -- use_distillation=False: missing-modality
     augmentation + segmentation loss only.
  C. distilled student -- use_distillation=True: same augmentation, plus
     the feature-distillation loss against the frozen teacher.

IMPORTANT: run_distillation_training's epoch/step budget is guarded the
same way oncoscope.training.train.run_training is (max_smoke_epochs /
allow_full_run) -- real multi-epoch training only happens when this is
called from the Colab notebook with allow_full_run=True, never from a
local CPU invocation. No real training run has been executed from this
module as of this commit; see tests/test_distillation_training.py for what
HAS been verified (gradient flow, optimizer-state change, checkpoint
resume), all on tiny synthetic patches, a handful of steps, CPU-only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from oncoscope.models.improved.augmentation import gaussian_noise_augmentation, random_modality_dropout
from oncoscope.models.improved.distillation import combined_distillation_loss
from oncoscope.training.train import load_checkpoint, per_region_dice, save_checkpoint, set_seed


@dataclass
class DistillationTrainingConfig:
    epochs: int
    learning_rate: float = 1e-4
    amp: bool = True
    seed: int = 123
    patience: int = 20
    checkpoint_dir: Path = Path("data/manifests/checkpoints")
    checkpoint_every: int = 1
    checkpoint_every_n_steps: int | None = None
    max_smoke_epochs: int = 2  # same safety pattern as TrainingConfig -- see run_training's docstring
    modality_dropout_p: float = 0.5
    flair_dropout_weight: float = 0.6
    noise_augmentation_p: float = 0.3
    noise_sigma: float = 0.05
    distillation_weight: float = 0.5
    use_distillation: bool = True


def train_step(
    teacher,
    student,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    config: DistillationTrainingConfig,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    generator: torch.Generator | None = None,
) -> dict:
    """One optimizer step. The teacher always sees the clean, complete
    image; the student sees an augmented copy (modality dropout + optional
    noise) -- this is what makes the distillation target meaningful (the
    teacher demonstrates what full-modality features look like for the
    exact same anatomy the student had to guess at from a degraded input).
    """
    images = batch["image"].to(device)
    labels = batch["label"].to(device)

    student_input, dropped = random_modality_dropout(
        images, p_drop_any=config.modality_dropout_p, flair_weight=config.flair_dropout_weight, generator=generator
    )
    student_input = gaussian_noise_augmentation(
        student_input, p_apply=config.noise_augmentation_p, sigma=config.noise_sigma, generator=generator
    )

    optimizer.zero_grad()
    with torch.amp.autocast(device.type, enabled=config.amp):
        if config.use_distillation:
            with torch.no_grad():
                _, teacher_feat = teacher(images)
            student_logits, student_feat = student(student_input)
            loss_out = combined_distillation_loss(
                student_logits, student_feat, teacher_feat, labels, distillation_weight=config.distillation_weight
            )
            loss = loss_out.total
            seg_loss_value = float(loss_out.segmentation.item())
            distill_loss_value = float(loss_out.distillation.item())
        else:
            student_logits, _ = student(student_input)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(student_logits, labels)
            seg_loss_value = float(loss.item())
            distill_loss_value = 0.0

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return {
        "loss": float(loss.item()),
        "seg_loss": seg_loss_value,
        "distill_loss": distill_loss_value,
        "dropped_channels": dropped,
    }


def run_distillation_training(
    teacher,
    student,
    train_loader,
    val_loader,
    config: DistillationTrainingConfig,
    run_id: str,
    manifest_sha256: str = "unknown",
    allow_full_run: bool = False,
    resume_from: Path | None = None,
) -> dict:
    if config.epochs > config.max_smoke_epochs and not allow_full_run:
        raise RuntimeError(
            f"epochs={config.epochs} exceeds max_smoke_epochs={config.max_smoke_epochs} and "
            "allow_full_run=False. Real distillation training only happens in the Colab "
            "notebook with this explicitly set -- see CLAUDE.md."
        )

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = teacher.to(device)
    student = student.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp and device.type == "cuda")
    generator = torch.Generator().manual_seed(config.seed)

    best_metric = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    start_epoch = 0

    resume_from = Path(resume_from) if resume_from is not None else None
    if resume_from is not None and resume_from.exists():
        ckpt = load_checkpoint(resume_from, student, optimizer, scheduler, scaler)
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", best_metric)

    last_ckpt_path = Path(config.checkpoint_dir) / f"{run_id}_last.pt"
    extra = {"manifest_sha256": manifest_sha256, "use_distillation": config.use_distillation, "seed": config.seed}

    for epoch in range(start_epoch, config.epochs):
        student.train()
        teacher.eval()
        total_loss, n_batches = 0.0, 0
        start = time.time()

        for step, batch in enumerate(train_loader):
            step_result = train_step(teacher, student, batch, optimizer, config, device, scaler, generator)
            total_loss += step_result["loss"]
            n_batches += 1
            if config.checkpoint_every_n_steps and (step + 1) % config.checkpoint_every_n_steps == 0:
                save_checkpoint(last_ckpt_path, student, optimizer, scheduler, epoch, best_metric, scaler, step=step, extra=extra)

        elapsed = time.time() - start
        val_stats = _validate_student(student, val_loader, device)
        scheduler.step()
        mean_dice = float(np.mean([val_stats["dice_TC"], val_stats["dice_WT"], val_stats["dice_ET"]])) if val_stats else 0.0
        history.append({
            "epoch": epoch, "train_loss": total_loss / max(n_batches, 1), "seconds_per_epoch": elapsed,
            **val_stats, "mean_dice": mean_dice,
        })

        improved = mean_dice > best_metric
        if improved:
            best_metric = mean_dice
            epochs_without_improvement = 0
            save_checkpoint(Path(config.checkpoint_dir) / f"{run_id}_best.pt", student, optimizer, scheduler, epoch, best_metric, scaler, extra=extra)
        else:
            epochs_without_improvement += 1

        if epoch % config.checkpoint_every == 0:
            save_checkpoint(last_ckpt_path, student, optimizer, scheduler, epoch, best_metric, scaler, extra=extra)

        if epochs_without_improvement >= config.patience:
            break

    return {"history": history, "best_metric": best_metric}


@torch.no_grad()
def _validate_student(student, val_loader, device) -> dict:
    student.eval()
    all_scores = []
    for batch in val_loader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        logits, _ = student(images)
        pred_binary = (torch.sigmoid(logits) > 0.5).float()
        all_scores.append(per_region_dice(pred_binary, labels))
    if not all_scores:
        return {"dice_TC": 0.0, "dice_WT": 0.0, "dice_ET": 0.0}
    keys = all_scores[0].keys()
    return {k: float(np.mean([s[k] for s in all_scores])) for k in keys}
