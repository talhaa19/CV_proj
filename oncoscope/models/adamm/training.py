"""Resumable training loop for AdaMM (directive sections 6, 12, 13: live
progress, checkpoint recovery, persistent overnight execution). Deliberately
reuses oncoscope.training.train's save_checkpoint/load_checkpoint (atomic
writes, full optimizer/scheduler/RNG state) rather than re-implementing
resumption machinery -- same convention as
oncoscope.models.improved.training, this project's existing (legacy-track)
distillation trainer.

IMPORTANT: this module has not trained on real data. No dataset exists yet
(see docs/handoff/ADAMM_DATASET_ACQUISITION.md) -- everything here is
exercised only on synthetic tensors in tests/test_adamm_training.py. The
same real-training guard pattern used throughout this project
(max_smoke_epochs / allow_full_run) applies here too.
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from oncoscope.evaluation.metrics import dice_per_channel
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator, discriminator_separation_loss
from oncoscope.models.adamm.lgrm import LesionPresenceHead
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher, joint_loss
from oncoscope.training.train import load_checkpoint, save_checkpoint, set_seed

LESION_REGION_NAMES = ("NET", "ED", "ET")  # matches lgrm.py's LESION_TYPES order


@dataclass
class AdaMMTrainingConfig:
    epochs: int
    model_config: AdaMMConfig = field(default_factory=AdaMMConfig)
    learning_rate: float = 1e-4
    seed: int = 123
    patience: int = 20
    checkpoint_dir: Path = Path("data/manifests/checkpoints")
    checkpoint_every_n_steps: int | None = None
    max_smoke_epochs: int = 2  # same safety pattern as oncoscope.training.train.run_training


class AdaMMTrainableBundle(nn.Module):
    """Wraps every trainable component (student, shared lesion head,
    discriminator) into a single nn.Module so the existing
    save_checkpoint/load_checkpoint (which take one `model`) work
    unmodified -- the frozen teacher is intentionally NOT included here: it
    never changes during training, so checkpointing it repeatedly would
    only waste disk space; it is reconstructed fresh (random init, since no
    AdaMM checkpoint exists -- see docs/handoff/ADAMM_EXECUTION_PROGRESS.md)
    or loaded separately by the caller."""

    def __init__(self, student: AdaMMStudent, lesion_head: LesionPresenceHead, discriminator: BottleneckDiscriminator):
        super().__init__()
        self.student = student
        self.lesion_head = lesion_head
        self.discriminator = discriminator


def train_step(
    teacher: AdaMMTeacher, bundle: AdaMMTrainableBundle,
    batch: dict,
    student_optimizer: torch.optim.Optimizer, disc_optimizer: torch.optim.Optimizer,
    config: AdaMMTrainingConfig,
) -> dict:
    """Two real, SEPARATELY-optimized steps per batch (2026-12-05 independent
    audit item 2, confirmed real bug, fixed here): a single shared optimizer
    over bundle.parameters() -- student+lesion_head+discriminator together --
    used to backpropagate the student's own fooling objective
    (-log(D(student)), inside joint_loss's bbdm term) straight into the
    discriminator's parameters too, since discriminator(...) appears in that
    computation's forward pass. That silently trained the discriminator to
    COOPERATE with being fooled instead of learning its own separation
    objective -- one function minimized by everyone is not a minimax game.

    STEP 1 (student_optimizer) updates only student+lesion_head: the
    discriminator's parameters are frozen (requires_grad_(False)) for this
    step, so no gradient reaches them even though the forward pass still
    reads the discriminator's current weights to compute the fooling loss.
    STEP 2 (disc_optimizer) updates only the discriminator, using the GARM
    features already computed in step 1 but DETACHED, so no gradient flows
    back into the student from the discriminator's own separation
    objective, and no second forward pass through teacher/student is
    needed.

    batch must provide 'x_complete' (B, 4, H, W, D), 'x_missing' (same
    shape, missing channels zero-filled), 'combination_id' (int, the 1..15
    id for the missing pattern), and 'ground_truth' (B, 3, H, W, D) in this
    module's NET/ED/ET convention (see lgrm.py)."""
    for p in bundle.discriminator.parameters():
        p.requires_grad_(False)
    student_optimizer.zero_grad()
    with torch.no_grad():
        teacher_out = teacher(batch["x_complete"])
    student_out = bundle.student(batch["x_missing"], batch["combination_id"])
    out = joint_loss(teacher_out, student_out, bundle.lesion_head, bundle.discriminator, batch["ground_truth"], config.model_config)
    out.total.backward()
    student_optimizer.step()
    for p in bundle.discriminator.parameters():
        p.requires_grad_(True)

    disc_optimizer.zero_grad()
    disc_loss = discriminator_separation_loss(
        bundle.discriminator, teacher_out["bottleneck"].detach(), student_out["bottleneck"].detach(),
    )
    disc_loss.backward()
    disc_optimizer.step()

    with torch.no_grad():
        pred = (torch.sigmoid(student_out["logits"]) >= 0.5).float()
        train_dice = dice_per_channel(pred, batch["ground_truth"])[0]  # per-region, this single-sample batch

    result = {
        "loss": out.total.item(), "mse": out.mse.item(), "bbdm": out.bbdm_total.item(),
        "lgrm": out.lgrm_total.item(), "seg": out.seg_total.item(), "disc": disc_loss.item(),
    }
    for i, region in enumerate(LESION_REGION_NAMES):
        result[f"train_dice_{region}"] = float(train_dice[i])
    return result


def _validate(teacher: AdaMMTeacher, bundle: AdaMMTrainableBundle, val_loader, config: AdaMMTrainingConfig) -> dict:
    """Real bug fixed (2026-12-05/06, ADAMM corrected-training directive):
    checkpoint selection used to be driven ONLY by `val_loss`, the mean
    joint loss -- which docs/handoff/ADAMM_TRAINING_AUDIT.md's §3c already
    confirmed is dominated by the adversarial/GSME terms, not segmentation
    quality (see run_adamm_final_delivery.py's own step 4/5, which already
    avoided this by re-evaluating with real Dice; this was the training
    loop's own in-the-loop best-checkpoint/patience criterion, a different
    code path that still had the bug). `val_loss` is kept here purely for
    diagnostics; the actual selection criterion `run_adamm_training` uses
    is `val_dice` (mean NET/ED/ET Dice, thresholded at 0.5 on the real
    student output `logits`), plus a per-region breakdown
    (`val_dice_NET`/`val_dice_ED`/`val_dice_ET`) so a reviewer can see which
    region drives the overall number.

    Fixed validation protocol: if `val_loader.collate_fn` exposes a
    `.sampler` with a `.reset()` (true of this project's `_StudentCollate`,
    see combination_sampling.BalancedCombinationSampler), it is reset here
    before iterating -- WITHOUT this, the sampler's round-robin position
    carries over from the end of the PREVIOUS epoch's validation pass, so
    the same physical val patient could be evaluated under a DIFFERENT
    missing-modality combination every epoch, confounding whether a Dice
    change between epochs reflects real learning or just a different
    condition. Resetting makes patient-at-position-i always see the same
    combination_id, every epoch, for the lifetime of this training run."""
    collate_fn = getattr(val_loader, "collate_fn", None)
    sampler = getattr(collate_fn, "sampler", None)
    if sampler is not None and hasattr(sampler, "reset"):
        sampler.reset()

    bundle.eval()
    total, n = 0.0, 0
    region_dice_sums = {region: 0.0 for region in LESION_REGION_NAMES}
    region_dice_counts = {region: 0 for region in LESION_REGION_NAMES}
    with torch.no_grad():
        for batch in val_loader:
            teacher_out = teacher(batch["x_complete"])
            student_out = bundle.student(batch["x_missing"], batch["combination_id"])
            out = joint_loss(teacher_out, student_out, bundle.lesion_head, bundle.discriminator, batch["ground_truth"], config.model_config)
            total += out.total.item()
            n += 1

            pred = (torch.sigmoid(student_out["logits"]) >= 0.5).float()
            dice = dice_per_channel(pred, batch["ground_truth"])[0]
            for i, region in enumerate(LESION_REGION_NAMES):
                value = float(dice[i])
                if not math.isnan(value):  # both pred and target empty for this region -- excluded, not counted as 0
                    region_dice_sums[region] += value
                    region_dice_counts[region] += 1
    bundle.train()

    result = {"val_loss": total / max(n, 1)}
    per_region_means = []
    for region in LESION_REGION_NAMES:
        mean_region_dice = region_dice_sums[region] / region_dice_counts[region] if region_dice_counts[region] > 0 else float("nan")
        result[f"val_dice_{region}"] = mean_region_dice
        if not math.isnan(mean_region_dice):
            per_region_means.append(mean_region_dice)
    result["val_dice"] = sum(per_region_means) / len(per_region_means) if per_region_means else float("nan")
    return result


def run_adamm_training(
    teacher: AdaMMTeacher, bundle: AdaMMTrainableBundle,
    train_loader, val_loader,
    config: AdaMMTrainingConfig,
    run_id: str,
    allow_full_run: bool = False,
    resume_from: Path | None = None,
    on_step=None,
    history_csv_path: Path | None = None,
) -> dict:
    """Resumable training loop. `on_step`: optional callable(dict) invoked
    once per real optimizer step with live progress info (directive section
    13's live-progress requirement) -- same additive, purely-observational
    pattern as oncoscope.models.improved.training.run_distillation_training's
    own on_step. `history_csv_path`: if given, every completed epoch's
    summary is appended immediately (flushed) -- directive section 6's
    "maintain a readable training-history CSV", persisted incrementally so
    a crash never loses already-completed epochs' records."""
    if config.epochs > config.max_smoke_epochs and not allow_full_run:
        raise RuntimeError(
            f"epochs={config.epochs} exceeds max_smoke_epochs={config.max_smoke_epochs} and allow_full_run=False. "
            "Real AdaMM training only happens with this explicitly set -- see CLAUDE.md and "
            "docs/handoff/ADAMM_DATASET_ACQUISITION.md (no real training has occurred yet)."
        )

    set_seed(config.seed)
    # Two separate optimizers (2026-12-05 independent audit item 2, see train_step's docstring for
    # why one shared optimizer over bundle.parameters() -- discriminator included -- was a real bug):
    # student_optimizer never touches discriminator parameters, and vice versa.
    student_optimizer = torch.optim.Adam(
        list(bundle.student.parameters()) + list(bundle.lesion_head.parameters()), lr=config.learning_rate,
    )
    disc_optimizer = torch.optim.Adam(bundle.discriminator.parameters(), lr=config.learning_rate)

    # best_metric is now val_dice (HIGHER is better) -- see _validate's docstring for why
    # joint val_loss (the old, lower-is-better criterion) was replaced.
    best_metric = float("-inf")
    epochs_without_improvement = 0
    history: list[dict] = []
    start_epoch = 0

    resume_from = Path(resume_from) if resume_from is not None else None
    if resume_from is not None and resume_from.exists():
        # load_checkpoint only restores ONE optimizer by signature (model_state + a single
        # optimizer_state) -- student_optimizer is restored through that existing path; disc_optimizer's
        # state is stashed in `extra` by _extra() below and restored manually here, additively, without
        # changing load_checkpoint/save_checkpoint's own signatures.
        ckpt = load_checkpoint(resume_from, bundle, student_optimizer)
        extra = ckpt.get("extra") or {}
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", best_metric)
        history = list(extra.get("history", []))
        epochs_without_improvement = extra.get("epochs_without_improvement", 0)
        if "disc_optimizer_state" in extra:
            disc_optimizer.load_state_dict(extra["disc_optimizer_state"])

    last_ckpt_path = Path(config.checkpoint_dir) / f"{run_id}_last.pt"

    def _extra() -> dict:
        return {
            "history": history, "epochs_without_improvement": epochs_without_improvement,
            "disc_optimizer_state": disc_optimizer.state_dict(),
        }

    if history_csv_path is not None:
        history_csv_path = Path(history_csv_path)
        history_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not history_csv_path.exists()

    stopped_early_for_patience = False
    for epoch in range(start_epoch, config.epochs):
        bundle.train()
        epoch_start = time.time()
        total_steps = len(train_loader) if hasattr(train_loader, "__len__") else None
        epoch_losses = []
        for step, batch in enumerate(train_loader):
            step_start = time.time()
            result = train_step(teacher, bundle, batch, student_optimizer, disc_optimizer, config)
            epoch_losses.append(result["loss"])
            if on_step is not None:
                on_step({
                    "run_id": run_id, "epoch": epoch, "total_epochs": config.epochs,
                    "step": step, "total_steps": total_steps,
                    **result,
                    "elapsed_seconds_this_step": time.time() - step_start,
                    "elapsed_seconds_this_epoch": time.time() - epoch_start,
                })
            if config.checkpoint_every_n_steps and (step + 1) % config.checkpoint_every_n_steps == 0:
                save_checkpoint(last_ckpt_path, bundle, student_optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, step=step, extra=_extra())

        val_stats = _validate(teacher, bundle, val_loader, config)
        epoch_record = {
            "epoch": epoch, "train_loss": sum(epoch_losses) / max(len(epoch_losses), 1),
            "seconds_per_epoch": time.time() - epoch_start, "optimizer_updates": len(epoch_losses),
            **val_stats,
        }
        history.append(epoch_record)

        if history_csv_path is not None:
            with open(history_csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=sorted(epoch_record.keys()))
                if write_header:
                    writer.writeheader()
                    write_header = False
                writer.writerow(epoch_record)

        val_dice = val_stats["val_dice"]
        improved = (not math.isnan(val_dice)) and val_dice > best_metric
        if improved:
            best_metric = val_dice
            epochs_without_improvement = 0
            save_checkpoint(Path(config.checkpoint_dir) / f"{run_id}_best.pt", bundle, student_optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, extra=_extra())
        else:
            epochs_without_improvement += 1

        save_checkpoint(last_ckpt_path, bundle, student_optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, extra=_extra())
        # Real gap fixed (2026-12-05/06, corrected-training directive, item 4): `last_ckpt_path` can
        # also be overwritten MID-epoch (checkpoint_every_n_steps above), so by itself it cannot be
        # trusted as "the last fully COMPLETED epoch" for recovery -- given this module's own
        # unresolved mid-epoch-resume limitation (docs/handoff/ADAMM_TRAINING_AUDIT.md item 11), a
        # genuinely-completed-epoch boundary checkpoint is kept separately, one per epoch, so a
        # recovery can always step back to a known-complete epoch rather than risk silently treating
        # a partial epoch as finished.
        save_checkpoint(Path(config.checkpoint_dir) / f"{run_id}_epoch{epoch}.pt", bundle, student_optimizer, scheduler=None, epoch=epoch, best_metric=best_metric, extra=_extra())

        if epochs_without_improvement >= config.patience:
            stopped_early_for_patience = True
            break

    return {"history": history, "best_metric": best_metric, "stopped_early_for_patience": stopped_early_for_patience}
