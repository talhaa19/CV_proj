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

from oncoscope.models.improved.augmentation import FLAIR_CHANNEL, gaussian_noise_augmentation, random_modality_dropout, zero_channels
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
    clean_dice_floor_tolerance: float = 0.05  # see _validate_student / checkpoint-selection below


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

    # Noise before dropout (audit-correction, M2-C): zero_channels sets dropped
    # channels to exactly 0.0 unconditionally, so applying dropout last guarantees
    # a channel marked missing never carries added noise as leftover fake signal.
    student_input = gaussian_noise_augmentation(
        images, p_apply=config.noise_augmentation_p, sigma=config.noise_sigma, generator=generator
    )
    student_input, dropped = random_modality_dropout(
        student_input, p_drop_any=config.modality_dropout_p, flair_weight=config.flair_dropout_weight, generator=generator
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
    on_step: "callable | None" = None,
) -> dict:
    """Resume semantics (audit-correction, M2-C): this is COMPLETED-EPOCH
    recovery, not true mid-batch recovery. A checkpoint saved at an epoch
    boundary resumes at epoch+1 as before. A checkpoint saved mid-epoch
    (via checkpoint_every_n_steps) now resumes by REPLAYING that same,
    not-yet-finished epoch from its start, rather than silently skipping
    the rest of it -- the previous version always did `start_epoch =
    ckpt['epoch'] + 1` regardless of whether `epoch` had actually finished,
    which silently discarded up to `checkpoint_every_n_steps - 1` steps of
    real compute on every resume from a mid-epoch snapshot. True mid-batch
    resumption (resuming a partially-consumed DataLoader at an exact
    sampler position) is NOT implemented -- documented here, not hidden,
    as the remaining limitation.

    `history`, `epochs_without_improvement`, and (on CUDA) the CUDA RNG
    state now round-trip through `extra` across a resume -- previously all
    three silently reset on every resume (history losing prior epochs'
    record, patience losing its counter so early stopping could behave
    incorrectly post-resume, CUDA RNG never captured at all). Resuming also
    now validates the loaded checkpoint's `manifest_sha256` and
    `use_distillation` flag against the current call's arguments and
    raises rather than silently continuing on a mismatch -- resuming a run
    against the wrong dataset subset or the wrong arm would otherwise fail
    silently, not loudly.

    `on_step` (CPU-overnight addition): optional callable invoked once per
    optimizer step with a dict (run_id, epoch, total_epochs, step,
    total_steps, loss, segmentation_loss, distillation_loss, lr,
    elapsed_seconds_this_epoch). Purely additive -- omitting it changes
    nothing about training itself; it exists so a caller (e.g. an overnight
    CPU orchestration script) can log/persist live per-step progress without
    this already-verified loop needing to know anything about logging,
    CPU/RAM measurement, or git checkpointing."""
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
    stopped_early_for_patience = False

    resume_from = Path(resume_from) if resume_from is not None else None
    if resume_from is not None and resume_from.exists():
        ckpt = load_checkpoint(resume_from, student, optimizer, scheduler, scaler)
        ckpt_extra = ckpt.get("extra") or {}

        prior_manifest = ckpt_extra.get("manifest_sha256")
        if prior_manifest is not None and prior_manifest != manifest_sha256:
            raise ValueError(
                f"resume_from={resume_from} was trained against manifest_sha256={prior_manifest!r}, "
                f"this call's manifest_sha256={manifest_sha256!r} -- refusing to resume across a "
                "different dataset subset."
            )
        prior_distillation_flag = ckpt_extra.get("use_distillation")
        if prior_distillation_flag is not None and prior_distillation_flag != config.use_distillation:
            raise ValueError(
                f"resume_from={resume_from} was trained with use_distillation={prior_distillation_flag}, "
                f"this call's config.use_distillation={config.use_distillation} -- refusing to resume "
                "a control run as a distilled run (or vice versa)."
            )

        # CPU-overnight-correction: the cosine scheduler's T_max is constructed from
        # config.epochs (above), and load_checkpoint's scheduler.load_state_dict overwrites
        # that freshly-constructed T_max with whatever T_max the checkpoint was ORIGINALLY
        # saved under -- CosineAnnealingLR.state_dict() includes T_max as plain instance
        # state, confirmed empirically (torch 2.15). This is fine as long as config.epochs
        # is the same across every call for a given run_id. It silently corrupts the LR
        # schedule if it ISN'T: a 1-epoch "probe" call (T_max=1) whose checkpoint is then
        # resumed by a "real" call with a larger config.epochs (as the GPU notebook's
        # probe-then-extend pattern does) leaves the scheduler permanently stuck at
        # T_max=1 for the rest of training -- confirmed by direct reproduction: LR
        # oscillates [0.0001, 0.0, 0.0001, 0.0, ...] every epoch instead of decaying
        # smoothly across the intended full budget, effectively zeroing the learning rate
        # on every other epoch. Same fail-loud pattern as the two checks above: a caller
        # MUST keep config.epochs constant across every call that resumes the same run_id
        # (a genuinely different epoch budget needs a fresh run_id/checkpoint path, not a
        # resume), or this raises instead of silently producing a corrupted schedule.
        prior_total_epochs = ckpt_extra.get("total_epochs")
        if prior_total_epochs is not None and prior_total_epochs != config.epochs:
            raise ValueError(
                f"resume_from={resume_from} was scheduled against config.epochs={prior_total_epochs}, "
                f"this call's config.epochs={config.epochs} -- resuming with a different total epoch "
                "budget would silently corrupt the CosineAnnealingLR schedule (T_max round-trips "
                "through the scheduler's own state_dict, so the loaded checkpoint's original T_max "
                "wins, not this call's). Use a fresh run_id for a genuinely different epoch budget "
                "instead of resuming this one."
            )

        epoch_completed = ckpt_extra.get("epoch_completed", True)  # old checkpoints (no flag) assumed epoch-complete
        start_epoch = ckpt["epoch"] + 1 if epoch_completed else ckpt["epoch"]
        best_metric = ckpt.get("best_metric", best_metric)
        history = list(ckpt_extra.get("history", []))
        epochs_without_improvement = ckpt_extra.get("epochs_without_improvement", 0)
        cuda_rng_state = ckpt_extra.get("cuda_rng_state")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng_state)

    last_ckpt_path = Path(config.checkpoint_dir) / f"{run_id}_last.pt"

    def _extra(epoch_completed: bool) -> dict:
        return {
            "manifest_sha256": manifest_sha256,
            "use_distillation": config.use_distillation,
            "seed": config.seed,
            "epoch_completed": epoch_completed,
            "history": history,
            "epochs_without_improvement": epochs_without_improvement,
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "total_epochs": config.epochs,
        }

    for epoch in range(start_epoch, config.epochs):
        student.train()
        teacher.eval()
        total_loss, n_batches = 0.0, 0
        start = time.time()

        total_steps = len(train_loader) if hasattr(train_loader, "__len__") else None
        for step, batch in enumerate(train_loader):
            step_result = train_step(teacher, student, batch, optimizer, config, device, scaler, generator)
            total_loss += step_result["loss"]
            n_batches += 1
            if on_step is not None:
                on_step({
                    "run_id": run_id, "epoch": epoch, "total_epochs": config.epochs,
                    "step": step, "total_steps": total_steps,
                    "loss": step_result["loss"], "segmentation_loss": step_result.get("seg_loss"),
                    "distillation_loss": step_result.get("distill_loss"),
                    "lr": optimizer.param_groups[0]["lr"], "elapsed_seconds_this_epoch": time.time() - start,
                })
            if config.checkpoint_every_n_steps and (step + 1) % config.checkpoint_every_n_steps == 0:
                save_checkpoint(
                    last_ckpt_path, student, optimizer, scheduler, epoch, best_metric, scaler,
                    step=step, extra=_extra(epoch_completed=False),
                )

        elapsed = time.time() - start
        val_stats = _validate_student(student, val_loader, device)
        scheduler.step()
        mean_dice = float(np.mean([val_stats["dice_TC"], val_stats["dice_WT"], val_stats["dice_ET"]])) if val_stats else 0.0
        mean_dice_missing_flair = (
            float(np.mean([val_stats["missing_flair_dice_TC"], val_stats["missing_flair_dice_WT"], val_stats["missing_flair_dice_ET"]]))
            if val_stats else 0.0
        )
        # Checkpoint-selection criterion (audit-correction, M2-C, confirmed finding #7): the
        # research objective is missing-modality robustness, not clean-condition accuracy, so
        # missing_flair Dice is the primary selection signal -- but gated by a clean-condition
        # floor (relative to the first epoch's clean Dice) so a checkpoint can never be selected
        # as "best" by sacrificing clean-input performance to look better on missing-FLAIR.
        clean_floor = (history[0]["mean_dice"] - config.clean_dice_floor_tolerance) if history else -1.0
        selection_score = mean_dice_missing_flair if mean_dice >= clean_floor else -1.0
        history.append({
            "epoch": epoch, "train_loss": total_loss / max(n_batches, 1), "seconds_per_epoch": elapsed,
            "optimizer_updates": n_batches, **val_stats, "mean_dice": mean_dice,
            "mean_dice_missing_flair": mean_dice_missing_flair, "selection_score": selection_score,
        })

        improved = selection_score > best_metric
        if improved:
            best_metric = selection_score
            epochs_without_improvement = 0
            save_checkpoint(
                Path(config.checkpoint_dir) / f"{run_id}_best.pt", student, optimizer, scheduler, epoch,
                best_metric, scaler, extra=_extra(epoch_completed=True),
            )
        else:
            epochs_without_improvement += 1

        if epoch % config.checkpoint_every == 0:
            save_checkpoint(
                last_ckpt_path, student, optimizer, scheduler, epoch, best_metric, scaler,
                extra=_extra(epoch_completed=True),
            )

        if epochs_without_improvement >= config.patience:
            stopped_early_for_patience = True
            break

    return {"history": history, "best_metric": best_metric, "stopped_early_for_patience": stopped_early_for_patience}


def export_deployment_state_dict(checkpoint_path: Path, output_path: Path) -> Path:
    """Converts a resumable training checkpoint (as written by
    save_checkpoint above -- a payload dict with model_state/optimizer_state/
    ... where model_state's keys are prefixed `model.` because they came
    from FeatureExtractingSegResNet.state_dict(), not the plain SegResNet)
    into a bare, plain-SegResNet-compatible state dict that
    oncoscope.inference.model_registry.import_improved_checkpoint can
    strictly load.

    Audit-correction (M2-C): Step 20 of the GPU notebook previously copied
    the raw training-checkpoint file directly as the "deployment" artifact.
    import_improved_checkpoint's strict load against the plain architecture
    would reject that outright -- neither the extra top-level keys
    (optimizer_state, scheduler_state, ...) nor the model.-prefixed
    parameter names match what build_reference_segresnet() expects. This
    function is the one production path that performs that conversion, so
    both the notebook and the round-trip test below exercise the same code
    rather than each re-deriving the key-stripping logic independently."""
    from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet

    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    wrapped_state = ckpt["model_state"]
    prefix = "model."
    plain_state = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in wrapped_state.items()}

    probe = build_reference_segresnet()
    result = probe.load_state_dict(plain_state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"deployment export of {checkpoint_path} produced an incompatible state dict: "
            f"missing={result.missing_keys} unexpected={result.unexpected_keys}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(plain_state, output_path)
    return output_path


@torch.no_grad()
def _validate_student(student, val_loader, device) -> dict:
    """Audit-correction (M2-C, confirmed finding #7): also measures
    missing-FLAIR Dice -- deterministically (always drops FLAIR via
    zero_channels, never a random draw) -- alongside the original
    clean-condition Dice, since the actual research objective is
    missing-modality robustness, not clean-condition accuracy alone. Both
    are returned; run_distillation_training's checkpoint-selection logic
    uses missing-FLAIR Dice as the primary signal, gated by a
    clean-condition floor (see DistillationTrainingConfig.clean_dice_floor_tolerance).

    The random-vs-deterministic *crop* half of this finding is a
    notebook-generator-side fix (which transform builds val_loader's
    dataset), not something this function controls -- it is correct
    regardless of what produced its batches."""
    student.eval()
    clean_scores, missing_flair_scores = [], []
    for batch in val_loader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        logits, _ = student(images)
        pred_binary = (torch.sigmoid(logits) > 0.5).float()
        clean_scores.append(per_region_dice(pred_binary, labels))

        flair_dropped = zero_channels(images, [FLAIR_CHANNEL])
        flair_logits, _ = student(flair_dropped)
        flair_pred_binary = (torch.sigmoid(flair_logits) > 0.5).float()
        missing_flair_scores.append(per_region_dice(flair_pred_binary, labels))

    if not clean_scores:
        empty = {"dice_TC": 0.0, "dice_WT": 0.0, "dice_ET": 0.0}
        return {**empty, **{f"missing_flair_{k}": 0.0 for k in empty}}
    keys = clean_scores[0].keys()
    out = {k: float(np.mean([s[k] for s in clean_scores])) for k in keys}
    out.update({f"missing_flair_{k}": float(np.mean([s[k] for s in missing_flair_scores])) for k in keys})
    return out
