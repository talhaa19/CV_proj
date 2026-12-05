"""Corrected, student-ONLY AdaMM training entry point (2026-12-05/06
directive: "ADAMM -- FINAL CORRECTED STUDENT TRAINING AND DELIVERY").

Unlike scripts/run_adamm_main_training.py (which still runs teacher
pretraining as Phase 1), this script:
  - loads the EXISTING, already-genuinely-trained teacher checkpoint
    (teacher_main_best.pt, 11 real epochs, verified finite) STRICTLY and
    freezes it -- the teacher is never retrained here.
  - builds a FRESH student, lesion head and discriminator from a
    documented seed (no state carried over from the defective run).
  - trains with the corrected two-optimizer AdaMM student loop
    (oncoscope.models.adamm.training.run_adamm_training, fixed 2026-12-05
    per the independent audit) and the corrected validation-Dice
    checkpoint-selection criterion (same module, fixed 2026-12-06).
  - uses run_id="student_corrected" (NOT "student_main") so its
    checkpoints/history never collide with or get confused for the
    archived defective run's files.

Run the correctness gate first (default): `--gate-only` runs ONLY the gate
(short, real-data pilot) and exits; omit it to run the gate then launch
the real training run; `--skip-gate` skips straight to training (only for
re-running after the gate has already passed once).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from oncoscope.evaluation.metrics import dice_per_channel  # noqa: E402
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator  # noqa: E402
from oncoscope.models.adamm.combination_sampling import combination_id_to_mask  # noqa: E402
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES  # noqa: E402
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher, joint_loss  # noqa: E402
from oncoscope.models.adamm.training import AdaMMTrainableBundle, AdaMMTrainingConfig, run_adamm_training, train_step  # noqa: E402
from oncoscope.preprocessing.adamm_transforms import (  # noqa: E402
    PRETREAT_MODALITY_ORDER,
    build_adamm_deterministic_validation_transforms,
    build_adamm_training_transforms,
)
from oncoscope.training.train import load_checkpoint, save_checkpoint, set_seed  # noqa: E402

import run_adamm_main_training as shared  # noqa: E402  -- reuses _RealDataset/_StudentCollate/DATASET_ROOT/SPLIT_PATH

ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
CHECKPOINT_DIR = ROOT / "data" / "manifests" / "checkpoints" / "adamm"
TEACHER_CHECKPOINT = CHECKPOINT_DIR / "teacher_main_best.pt"
LOG_PATH = ARTIFACT_DIR / "student_corrected_training.log"
JSONL_PROGRESS_PATH = ARTIFACT_DIR / "student_corrected_training_progress.jsonl"
ADAPTER_USAGE_PATH = ARTIFACT_DIR / "adapter_usage_counts_corrected.json"
SUMMARY_PATH = ARTIFACT_DIR / "training_summary_corrected.json"
RUN_ID = "student_corrected"

DOCUMENTED_SEED = 20261206  # fixed, documented per the directive's explicit ask -- this submission's date, YYYYMMDD


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")
        f.flush()


def _load_teacher_strict(model_config: AdaMMConfig) -> AdaMMTeacher:
    if not TEACHER_CHECKPOINT.exists():
        raise RuntimeError(f"required teacher checkpoint missing: {TEACHER_CHECKPOINT}")
    teacher = AdaMMTeacher(model_config)
    ckpt = torch.load(TEACHER_CHECKPOINT, map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    result = teacher.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"teacher checkpoint load is not strict: missing={result.missing_keys} unexpected={result.unexpected_keys}")
    for v in state.values():
        if torch.is_tensor(v) and not torch.isfinite(v).all():
            raise RuntimeError("teacher checkpoint contains non-finite parameters -- refusing to use as distillation reference")
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    log(f"Teacher loaded STRICTLY from {TEACHER_CHECKPOINT} (epoch={ckpt.get('epoch')}, best_metric={ckpt.get('best_metric')}), frozen.")
    return teacher


def _build_fresh_bundle(model_config: AdaMMConfig, seed: int) -> AdaMMTrainableBundle:
    set_seed(seed)
    student = AdaMMStudent(model_config)
    lesion_channels = student.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=student.encoder.bottleneck_channels)
    log(f"Fresh student/lesion_head/discriminator initialized from documented seed={seed}.")
    return AdaMMTrainableBundle(student, lesion_head, discriminator)


# --------------------------------------------------------------------- gate --
def run_correctness_gate(model_config: AdaMMConfig, patch_size: int, n_pilot_patients: int = 15) -> dict:
    """Short, REAL-data pilot (directive's explicit "not another full
    throwaway training epoch") exercising every property the directive
    asks to verify before the long run starts. Raises on the first failed
    check -- never prints a false "PASSED"."""
    log(f"CORRECTNESS GATE: starting, {n_pilot_patients} real train patients, patch_size={patch_size}")
    split = json.loads(shared.SPLIT_PATH.read_text())["split"]
    pilot_train_ids = split["train"][:n_pilot_patients]
    assert len(pilot_train_ids) == n_pilot_patients, f"split has fewer than {n_pilot_patients} train patients"

    teacher = _load_teacher_strict(model_config)
    teacher_params_before = [p.clone() for p in teacher.parameters()]

    bundle = _build_fresh_bundle(model_config, seed=DOCUMENTED_SEED)
    student_optimizer = torch.optim.Adam(list(bundle.student.parameters()) + list(bundle.lesion_head.parameters()), lr=1e-4)
    disc_optimizer = torch.optim.Adam(bundle.discriminator.parameters(), lr=1e-4)
    student_params_before = {n: p.clone() for n, p in bundle.student.named_parameters()}
    disc_params_before = [p.clone() for p in bundle.discriminator.parameters()]

    train_tf = build_adamm_training_transforms(patch_size=patch_size)
    dataset = shared._RealDataset(pilot_train_ids, train_tf, patch_size)
    collate = shared._StudentCollate()
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=collate)

    config = AdaMMTrainingConfig(epochs=1, model_config=model_config, max_smoke_epochs=0)
    seg_losses, step_times = [], []
    for step, batch in enumerate(loader):
        t0 = time.time()
        result = train_step(teacher, bundle, batch, student_optimizer, disc_optimizer, config)
        step_times.append(time.time() - t0)
        # Only the core LOSS terms must always be finite -- the per-region train_dice_* values are
        # legitimately NaN whenever a 64^3 random training patch happens to contain no voxels of
        # that region in EITHER prediction or ground truth (both-empty is undefined, by the same
        # convention as oncoscope.evaluation.metrics.safe_mean -- not a correctness bug).
        for key in ("loss", "mse", "bbdm", "lgrm", "seg", "disc"):
            value = result[key]
            if value != value or value in (float("inf"), float("-inf")):  # NaN/inf check without importing math
                raise RuntimeError(f"GATE FAILED: non-finite {key}={value} at pilot step {step}")
        seg_losses.append(result["seg"])
        log(f"  pilot step {step}: loss={result['loss']:.4f} seg={result['seg']:.4f} disc={result['disc']:.4f} combination_id={batch['combination_id']}")

    # 1. Teacher actually frozen: identical parameters after real optimizer steps.
    for before, after in zip(teacher_params_before, teacher.parameters()):
        if not torch.equal(before, after):
            raise RuntimeError("GATE FAILED: teacher parameters changed -- freezing is broken")
    log("  [PASS] teacher parameters unchanged after pilot training steps")

    # 2. Student parameters actually moved (a real optimizer step, not a no-op).
    student_params_after = dict(bundle.student.named_parameters())
    if not any(not torch.equal(student_params_before[n], student_params_after[n]) for n in student_params_before):
        raise RuntimeError("GATE FAILED: no student parameter changed across the pilot")
    log("  [PASS] student parameters actually changed")

    # 3. Discriminator parameters actually moved (its own separate step).
    if not any(not torch.equal(b, a) for b, a in zip(disc_params_before, bundle.discriminator.parameters())):
        raise RuntimeError("GATE FAILED: no discriminator parameter changed across the pilot")
    log("  [PASS] discriminator parameters actually changed (its own separation step)")

    # 4. Direct segmentation supervision: seg_total is finite and non-trivially nonzero.
    if not all(s > 0 for s in seg_losses):
        raise RuntimeError(f"GATE FAILED: segmentation loss was not positive/finite every pilot step: {seg_losses}")
    log(f"  [PASS] direct segmentation supervision present every step (seg loss range {min(seg_losses):.4f}-{max(seg_losses):.4f})")

    # 5. Finite losses/gradients already enforced inline above (NaN check per result dict) --
    #    additionally confirm every trainable parameter's gradient is finite right now.
    for module in (bundle.student, bundle.lesion_head, bundle.discriminator):
        for name, p in module.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError(f"GATE FAILED: non-finite gradient on {module.__class__.__name__}.{name}")
    log("  [PASS] all gradients finite")

    # 6. Each modality combination routes to the correct adapter -- isolated forward+backward
    #    check (not through the optimizer, so prior steps' gradients can't mask this).
    probe_student = AdaMMStudent(model_config)
    for p in probe_student.parameters():
        p.requires_grad_(True)
    x = torch.randn(1, len(PRETREAT_MODALITY_ORDER), 16, 16, 16)
    for combination_id in range(1, 16):
        probe_student.zero_grad()
        out = probe_student(x, combination_id)
        out["logits"].sum().backward()
        selected_adapter = probe_student.adapter_bank.adapters[str(combination_id)]
        for other_id, adapter in probe_student.adapter_bank.adapters.items():
            has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in adapter.parameters())
            if int(other_id) == combination_id:
                if not has_grad:
                    raise RuntimeError(f"GATE FAILED: selected adapter {combination_id} received no gradient")
            elif has_grad:
                raise RuntimeError(f"GATE FAILED: non-selected adapter {other_id} received gradient while routing combination {combination_id}")
    log("  [PASS] every one of the 15 combinations routes to exactly its own adapter, no cross-talk")

    # 7. All 15 adapters receive actual optimizer updates over the pilot (15 patients, round-robin
    #    sampler starting at id 1 -- exactly one full cycle).
    usage = collate.sampler.usage_counts
    never_used = [cid for cid, count in usage.items() if count == 0]
    if never_used:
        raise RuntimeError(f"GATE FAILED: combinations never sampled in the pilot: {never_used}")
    log(f"  [PASS] all 15 combinations received at least one real optimizer update: {usage}")

    # 8. Checkpoint export + strict re-load round-trip.
    from oncoscope.models.adamm.deployment import export_student_deployment_state_dicts, export_teacher_deployment_state_dict
    gate_ckpt_dir = ARTIFACT_DIR / "correctness_gate_scratch"
    gate_ckpt_dir.mkdir(parents=True, exist_ok=True)
    gate_student_ckpt = gate_ckpt_dir / "gate_student.pt"
    save_checkpoint(gate_student_ckpt, bundle, student_optimizer, scheduler=None, epoch=0, best_metric=0.0)
    export_student_deployment_state_dicts(gate_student_ckpt, gate_ckpt_dir / "gate_student_deploy.pt", gate_ckpt_dir / "gate_lesion_deploy.pt", model_config)
    export_teacher_deployment_state_dict(TEACHER_CHECKPOINT, gate_ckpt_dir / "gate_teacher_deploy.pt", model_config)
    log("  [PASS] checkpoint export + strict re-load round-trip succeeded for both student and teacher")

    mean_step_seconds = sum(step_times) / len(step_times)
    log(f"CORRECTNESS GATE: ALL CHECKS PASSED. Mean real step time (patch_size={patch_size}): {mean_step_seconds:.2f}s")
    return {"mean_step_seconds": mean_step_seconds, "n_pilot_steps": len(step_times), "usage_counts": usage}


# ----------------------------------------------------------------- training --
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-hours", type=float, default=3.0, help="corrected student training budget in hours (directive authorizes up to 3)")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=16, help="MUST match the teacher checkpoint's base_channels (16, confirmed)")
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DOCUMENTED_SEED)
    parser.add_argument("--gate-only", action="store_true", help="run only the correctness gate, then exit (no long training run)")
    parser.add_argument("--skip-gate", action="store_true", help="skip the correctness gate (only for re-runs after it has already passed once)")
    parser.add_argument("--n-gate-pilot-patients", type=int, default=15)
    args = parser.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.n_threads)
    model_config = AdaMMConfig(base_channels=args.base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)

    if not args.skip_gate:
        gate_result = run_correctness_gate(model_config, patch_size=args.patch_size, n_pilot_patients=args.n_gate_pilot_patients)
    else:
        gate_result = None
        log("Gate SKIPPED (--skip-gate) -- only valid for a re-run after the gate already passed once this cycle.")

    if args.gate_only:
        log("GATE-ONLY mode: exiting without launching the long training run.")
        return

    log(f"Proceeding to corrected student training. total_hours={args.total_hours}, seed={args.seed}, run_id={RUN_ID}")
    split = json.loads(shared.SPLIT_PATH.read_text())["split"]
    train_ids, val_ids, test_ids = split["train"], split["val"], split["test"]
    log(f"Split: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} (test never touched)")

    teacher = _load_teacher_strict(model_config)

    student_train_tf = build_adamm_training_transforms(patch_size=args.patch_size)
    student_val_tf = build_adamm_deterministic_validation_transforms(patch_size=args.patch_size)

    def on_step(info: dict) -> None:
        with open(JSONL_PROGRESS_PATH, "a") as f:
            f.write(json.dumps(info) + "\n")
            f.flush()
        if info.get("step", 0) == 0 or (info.get("total_steps") and (info["step"] + 1) % 5 == 0):
            log(f"epoch {info['epoch']}/{info['total_epochs']} step {info['step']}/{info.get('total_steps')} loss={info['loss']:.4f} seg={info.get('seg', float('nan')):.4f}")

    bundle = _build_fresh_bundle(model_config, seed=args.seed)
    probe_collate = shared._StudentCollate()
    probe_train_loader = torch.utils.data.DataLoader(shared._RealDataset(train_ids, student_train_tf, args.patch_size), batch_size=1, shuffle=True, collate_fn=probe_collate)
    probe_val_loader = torch.utils.data.DataLoader(shared._RealDataset(val_ids, student_val_tf, args.patch_size), batch_size=1, collate_fn=probe_collate)
    probe_config = AdaMMTrainingConfig(epochs=1, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, max_smoke_epochs=0, seed=args.seed)
    t0 = time.time()
    # Independent audit fix (2026-12-05): the probe epoch's weights are discarded (a fresh
    # bundle is built below for the real run), so its history row must not be mixed into the
    # real run's own history file either -- it previously shared history_csv_path with the
    # real run below, producing a spurious duplicate "epoch 0" row in the genuine artifact.
    run_adamm_training(teacher, bundle, probe_train_loader, probe_val_loader, probe_config, run_id=f"{RUN_ID}_probe", allow_full_run=True, on_step=on_step, history_csv_path=ARTIFACT_DIR / "student_corrected_training_history_probe.csv")
    probe_epoch_seconds = time.time() - t0
    remaining_seconds = max(0.0, args.total_hours * 3600 - probe_epoch_seconds)
    additional_epochs = max(0, int(remaining_seconds / max(probe_epoch_seconds, 1)))
    total_epochs = 1 + additional_epochs
    log(f"Probe epoch (counts as epoch 0 of the real run's budget) took {probe_epoch_seconds/60:.1f} min over {len(train_ids)} patients -> training up to {total_epochs} total epochs within {args.total_hours}h budget.")

    # Fresh bundle for the REAL run -- the probe's one epoch of weight movement is discarded, same
    # probe-then-extend discipline as scripts/run_adamm_main_training.py's teacher/student probes,
    # so the reported epoch count is a genuine budget estimate, not a biased one from a shorter probe.
    bundle = _build_fresh_bundle(model_config, seed=args.seed)
    main_collate = shared._StudentCollate()
    train_loader = torch.utils.data.DataLoader(shared._RealDataset(train_ids, student_train_tf, args.patch_size), batch_size=1, shuffle=True, collate_fn=main_collate)
    val_loader = torch.utils.data.DataLoader(shared._RealDataset(val_ids, student_val_tf, args.patch_size), batch_size=1, collate_fn=shared._StudentCollate())
    config = AdaMMTrainingConfig(epochs=total_epochs, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, checkpoint_every_n_steps=50, max_smoke_epochs=0, seed=args.seed)

    resume_path = CHECKPOINT_DIR / f"{RUN_ID}_last.pt"
    resume_from = resume_path if resume_path.exists() else None
    if resume_from is not None:
        log(f"Resuming the CORRECTED run's own prior progress from {resume_from} (not the defective run's checkpoints -- different run_id).")

    result = run_adamm_training(
        teacher, bundle, train_loader, val_loader, config, run_id=RUN_ID,
        allow_full_run=True, resume_from=resume_from, on_step=on_step,
        history_csv_path=ARTIFACT_DIR / "student_corrected_training_history.csv",
    )
    ADAPTER_USAGE_PATH.write_text(json.dumps({"usage_counts": main_collate.sampler.usage_counts}, indent=2))
    log(f"Real per-combination optimizer-update counts (corrected run) written to {ADAPTER_USAGE_PATH}: {main_collate.sampler.usage_counts}")

    summary = {
        "run_id": RUN_ID, "seed": args.seed, "patch_size": args.patch_size, "base_channels": args.base_channels,
        "total_hours_authorized": args.total_hours, "total_epochs_planned": total_epochs,
        "epochs_completed": len(result["history"]), "best_val_dice": result["best_metric"],
        "stopped_early_for_patience": result["stopped_early_for_patience"],
        "gate_result": gate_result, "teacher_checkpoint": str(TEACHER_CHECKPOINT),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    log(f"ALL DONE. Summary written to {SUMMARY_PATH}: {summary}")


if __name__ == "__main__":
    main()
