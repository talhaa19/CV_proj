"""Teacher pretraining for AdaMM -- directive requirement, stated explicitly:
"Follow the paper's teacher-student training strategy. Never rely on a
randomly initialized frozen teacher and present its outputs as meaningful
pretrained knowledge." No author-released AdaMM checkpoint exists (confirmed,
see docs/handoff/ADAMM_EXECUTION_PROGRESS.md), so this project's teacher must
be trained from scratch on complete-modality inputs BEFORE it is frozen and
used as a distillation reference -- the paper's own teacher branch is "a
high-quality segmentation [model] using complete multi-modal inputs" (Section
3 intro), which an untrained random network manifestly is not.

Segmentation-only loss (BCE + soft Dice) -- no distillation terms, since the
teacher trains alone, before any student/GARM/BBDM/LGRM involvement."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from oncoscope.models.adamm.model import AdaMMConfig, AdaMMTeacher
from oncoscope.training.train import load_checkpoint, save_checkpoint, set_seed


@dataclass
class TeacherPretrainConfig:
    epochs: int
    model_config: AdaMMConfig = field(default_factory=AdaMMConfig)
    learning_rate: float = 1e-4
    seed: int = 123
    checkpoint_dir: Path = Path("data/manifests/checkpoints")
    checkpoint_every_n_steps: int | None = None
    max_smoke_epochs: int = 2


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(2, prob.dim()))
    intersection = (prob * target).sum(dim=dims)
    union = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = (2 * intersection + eps) / (union + eps)
    return (1.0 - dice).mean()


def teacher_train_step(teacher: AdaMMTeacher, batch: dict, optimizer: torch.optim.Optimizer) -> dict:
    optimizer.zero_grad()
    out = teacher(batch["x_complete"])
    bce = F.binary_cross_entropy_with_logits(out["logits"], batch["ground_truth"])
    dice = _soft_dice_loss(out["logits"], batch["ground_truth"])
    loss = bce + dice
    loss.backward()
    optimizer.step()
    return {"loss": loss.item(), "bce": bce.item(), "dice_loss": dice.item()}


def _validate_teacher(teacher: AdaMMTeacher, val_loader) -> dict:
    teacher.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            out = teacher(batch["x_complete"])
            bce = F.binary_cross_entropy_with_logits(out["logits"], batch["ground_truth"])
            dice = _soft_dice_loss(out["logits"], batch["ground_truth"])
            total += (bce + dice).item()
            n += 1
    teacher.train()
    return {"val_loss": total / max(n, 1)}


def pretrain_teacher(
    teacher: AdaMMTeacher, train_loader, val_loader, config: TeacherPretrainConfig,
    run_id: str, allow_full_run: bool = False, resume_from: Path | None = None,
    on_step=None, history_csv_path: Path | None = None,
) -> dict:
    """Same safety-gate / resumable-checkpoint / on_step-callback conventions
    as oncoscope.models.adamm.training.run_adamm_training -- deliberately
    kept structurally parallel rather than inventing a different pattern for
    this one extra phase."""
    if config.epochs > config.max_smoke_epochs and not allow_full_run:
        raise RuntimeError(
            f"epochs={config.epochs} exceeds max_smoke_epochs={config.max_smoke_epochs} and allow_full_run=False. "
            "Real teacher pretraining only happens with this explicitly set."
        )

    set_seed(config.seed)
    optimizer = torch.optim.Adam(teacher.parameters(), lr=config.learning_rate)
    best_metric = float("inf")
    history: list[dict] = []
    start_epoch = 0

    resume_from = Path(resume_from) if resume_from is not None else None
    if resume_from is not None and resume_from.exists():
        ckpt = load_checkpoint(resume_from, teacher, optimizer)
        extra = ckpt.get("extra") or {}
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", best_metric)
        history = list(extra.get("history", []))

    last_ckpt_path = Path(config.checkpoint_dir) / f"{run_id}_last.pt"

    import csv
    if history_csv_path is not None:
        history_csv_path = Path(history_csv_path)
        history_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not history_csv_path.exists()

    for epoch in range(start_epoch, config.epochs):
        teacher.train()
        epoch_start = time.time()
        total_steps = len(train_loader) if hasattr(train_loader, "__len__") else None
        epoch_losses = []
        for step, batch in enumerate(train_loader):
            step_start = time.time()
            result = teacher_train_step(teacher, batch, optimizer)
            epoch_losses.append(result["loss"])
            if on_step is not None:
                on_step({
                    "run_id": run_id, "phase": "teacher_pretrain", "epoch": epoch, "total_epochs": config.epochs,
                    "step": step, "total_steps": total_steps, **result,
                    "elapsed_seconds_this_step": time.time() - step_start, "elapsed_seconds_this_epoch": time.time() - epoch_start,
                })
            if config.checkpoint_every_n_steps and (step + 1) % config.checkpoint_every_n_steps == 0:
                save_checkpoint(last_ckpt_path, teacher, optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, step=step, extra={"history": history})

        val_stats = _validate_teacher(teacher, val_loader)
        epoch_record = {"epoch": epoch, "train_loss": sum(epoch_losses) / max(len(epoch_losses), 1), "seconds_per_epoch": time.time() - epoch_start, "optimizer_updates": len(epoch_losses), **val_stats}
        history.append(epoch_record)

        if history_csv_path is not None:
            with open(history_csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=sorted(epoch_record.keys()))
                if write_header:
                    writer.writeheader()
                    write_header = False
                writer.writerow(epoch_record)

        if val_stats["val_loss"] < best_metric:
            best_metric = val_stats["val_loss"]
            save_checkpoint(Path(config.checkpoint_dir) / f"{run_id}_best.pt", teacher, optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, extra={"history": history})
        save_checkpoint(last_ckpt_path, teacher, optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, extra={"history": history})

    return {"history": history, "best_metric": best_metric}
