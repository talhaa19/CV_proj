"""Master AdaMM training orchestration: Phase 1 (teacher pretraining on
real complete-modality data, since no AdaMM checkpoint exists -- directive's
explicit "never rely on a randomly initialized frozen teacher" requirement)
followed by Phase 2 (student distillation with the now-genuinely-trained,
frozen teacher). Designed to run as a detached, persistent process
(directive section 11/19: "must continue independently of the Claude Code
session"venv) -- see scripts/launch_adamm_training.ps1.

Budget split (command-line configurable, see --help): a fixed fraction of
the total authorized hours goes to teacher pretraining, the remainder to
student distillation, with a final reserved fraction left untouched for
validation/evaluation (handled by a separate script, not this one, so a
training crash never eats into evaluation time that was already reserved
by simply not starting it).

Live progress (directive section 11): every step's info is printed
(flushed) and appended to a per-run JSONL log, plus the existing CSV
history from training.py/teacher_training.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.models.adamm.backbone import modality_mask_to_combination_id
from oncoscope.models.adamm.bbdm import BottleneckDiscriminator
from oncoscope.models.adamm.combination_sampling import BalancedCombinationSampler, combination_id_to_mask
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher
from oncoscope.models.adamm.teacher_training import TeacherPretrainConfig, pretrain_teacher
from oncoscope.models.adamm.training import AdaMMTrainableBundle, AdaMMTrainingConfig, run_adamm_training
from oncoscope.preprocessing.adamm_transforms import (
    PRETREAT_MODALITY_ORDER,
    build_adamm_deterministic_validation_transforms,
    build_adamm_training_transforms,
    patient_files,
)

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"
CHECKPOINT_DIR = ROOT / "data" / "manifests" / "checkpoints" / "adamm"
ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
LOG_PATH = ARTIFACT_DIR / "training.log"
JSONL_PROGRESS_PATH = ARTIFACT_DIR / "training_progress.jsonl"
ADAPTER_USAGE_PATH = ARTIFACT_DIR / "adapter_usage_counts.json"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")
        f.flush()


def make_on_step_logger():
    def on_step(info: dict) -> None:
        proc = psutil.Process()
        info = {
            **info,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "rss_mb": proc.memory_info().rss / 1e6,
            "wall_time": time.time(),
        }
        with open(JSONL_PROGRESS_PATH, "a") as f:
            f.write(json.dumps(info) + "\n")
            f.flush()
        if info.get("step", 0) == 0 or (info.get("total_steps") and (info["step"] + 1) % 5 == 0):
            log(
                f"[{info.get('phase', info.get('run_id'))}] epoch {info['epoch']}/{info['total_epochs']} "
                f"step {info['step']}/{info.get('total_steps')} loss={info['loss']:.4f} "
                f"rss={info['rss_mb']:.0f}MB cpu={info['cpu_percent']:.0f}%"
            )
    return on_step


class _RealDataset(torch.utils.data.Dataset):
    def __init__(self, patient_ids: list[str], transform, patch_size: int):
        self.patient_ids = patient_ids
        self.transform = transform
        self.patch_size = patch_size

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        files = patient_files(DATASET_ROOT / pid, pid)
        out = self.transform(files)
        sample = out[0] if isinstance(out, list) else out
        image = torch.as_tensor(sample["image"]).float()
        label = torch.as_tensor(sample["label"]).float()
        return {"x_complete": image, "ground_truth": label, "patient_id": pid}


def _collate(batch):
    assert len(batch) == 1, "this project's loaders use batch size 1 throughout (see oncoscope.models.improved.training)"
    return {"x_complete": batch[0]["x_complete"].unsqueeze(0), "ground_truth": batch[0]["ground_truth"].unsqueeze(0), "patient_id": batch[0]["patient_id"]}


class _StudentCollate:
    """Real bug found and fixed (2026-12-05, independent audit, confirmed):
    this used to hardcode a single fixed missing-modality combination
    (zeroing channel 0) for EVERY step across all epochs, mislabeled
    "missing-FLAIR" in a comment when channel 0 is actually T1 per
    PRETREAT_MODALITY_ORDER -- real coverage was 1 of the 15 Adapter Bank
    entries, not 15. See docs/handoff/ADAMM_TRAINING_AUDIT.md section 4.

    Now samples a deterministic, balanced combination per step via
    BalancedCombinationSampler (round-robin over all 15 non-empty
    combinations, including the complete-modality one), uses
    PRETREAT_MODALITY_ORDER as the authoritative channel order (not a
    hardcoded index), and tracks real per-combination usage counts."""

    def __init__(self):
        self.sampler = BalancedCombinationSampler(n_modalities=len(PRETREAT_MODALITY_ORDER))

    def __call__(self, batch: list) -> dict:
        item = batch[0]
        x_complete = item["x_complete"].unsqueeze(0)
        combination_id = self.sampler.next_combination_id()
        present = combination_id_to_mask(combination_id, len(PRETREAT_MODALITY_ORDER))
        x_missing = x_complete.clone()
        for channel_idx, is_present in enumerate(present):
            if not is_present:
                x_missing[:, channel_idx] = 0.0
        return {
            "x_complete": x_complete, "x_missing": x_missing,
            "combination_id": combination_id,
            "ground_truth": item["ground_truth"].unsqueeze(0),
            "patient_id": item["patient_id"],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-hours", type=float, required=True)
    parser.add_argument("--teacher-fraction", type=float, default=0.35, help="fraction of total-hours spent on teacher pretraining")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--max-dev-patients", type=int, default=0, help="0 = use the full dev cohort")
    args = parser.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.n_threads)
    on_step = make_on_step_logger()

    if not SPLIT_PATH.exists():
        log(f"FATAL: {SPLIT_PATH} missing -- run scripts/run_adamm_dataset_validation.py first.")
        sys.exit(1)
    split = json.loads(SPLIT_PATH.read_text())["split"]
    train_ids, val_ids, test_ids = split["train"], split["val"], split["test"]
    if args.max_dev_patients:
        train_ids = train_ids[: args.max_dev_patients]
    log(f"Split loaded: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} (test never touched by this script)")

    model_config = AdaMMConfig(base_channels=args.base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
    teacher_train_tf = build_adamm_training_transforms(patch_size=args.patch_size)
    teacher_val_tf = build_adamm_deterministic_validation_transforms(patch_size=args.patch_size)
    teacher_train_loader = torch.utils.data.DataLoader(_RealDataset(train_ids, teacher_train_tf, args.patch_size), batch_size=1, shuffle=True, collate_fn=_collate)
    teacher_val_loader = torch.utils.data.DataLoader(_RealDataset(val_ids, teacher_val_tf, args.patch_size), batch_size=1, collate_fn=_collate)

    teacher = AdaMMTeacher(model_config)
    teacher_budget_seconds = args.total_hours * 3600 * args.teacher_fraction
    teacher_resume = CHECKPOINT_DIR / "teacher_pretrain_last.pt"
    log(f"PHASE 1: teacher pretraining, budget {teacher_budget_seconds/3600:.2f}h")

    t_phase1_start = time.time()
    # Probe one real epoch to estimate feasible epoch count within budget -- same time-budgeted pattern
    # as the M2-C GPU notebook's own probe-then-extend design, but WITHOUT that design's resume bug
    # (fixed in commit d656687): this probe uses its OWN throwaway run_id, never resumed into the real run.
    probe_config = TeacherPretrainConfig(epochs=1, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, max_smoke_epochs=0)
    t0 = time.time()
    pretrain_teacher(teacher, teacher_train_loader, teacher_val_loader, probe_config, run_id="teacher_probe", allow_full_run=True, on_step=on_step, history_csv_path=ARTIFACT_DIR / "teacher_training_history.csv")
    one_epoch_seconds = time.time() - t0
    remaining = max(0.0, teacher_budget_seconds - one_epoch_seconds)
    additional_epochs = max(0, int(remaining / max(one_epoch_seconds, 1)))
    teacher_epochs = 1 + additional_epochs
    log(f"Teacher: 1 probe epoch took {one_epoch_seconds/60:.1f} min -> training {teacher_epochs} total epochs within budget")

    teacher_config = TeacherPretrainConfig(epochs=teacher_epochs, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, checkpoint_every_n_steps=50, max_smoke_epochs=0)
    teacher = AdaMMTeacher(model_config)  # fresh instance -- the probe's weights are discarded, same as the M2-C pattern
    teacher_result = pretrain_teacher(teacher, teacher_train_loader, teacher_val_loader, teacher_config, run_id="teacher_main", allow_full_run=True, on_step=on_step, history_csv_path=ARTIFACT_DIR / "teacher_training_history.csv")
    log(f"PHASE 1 done in {(time.time()-t_phase1_start)/60:.1f} min. Best val_loss={teacher_result['best_metric']:.4f}")

    best_teacher_path = CHECKPOINT_DIR / "teacher_main_best.pt"
    if best_teacher_path.exists():
        from oncoscope.training.train import load_checkpoint
        load_checkpoint(best_teacher_path, teacher)
        log(f"Loaded best teacher checkpoint from {best_teacher_path}")
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    student_train_tf = build_adamm_training_transforms(patch_size=args.patch_size)
    student_val_tf = build_adamm_deterministic_validation_transforms(patch_size=args.patch_size)
    probe_collate = _StudentCollate()  # throwaway, own sampler -- never mixed into the main run's reported usage counts
    probe_student_train_loader = torch.utils.data.DataLoader(_RealDataset(train_ids, student_train_tf, args.patch_size), batch_size=1, shuffle=True, collate_fn=probe_collate)
    probe_student_val_loader = torch.utils.data.DataLoader(_RealDataset(val_ids, student_val_tf, args.patch_size), batch_size=1, collate_fn=probe_collate)

    lesion_channels = teacher.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)
    student = AdaMMStudent(model_config)
    bundle = AdaMMTrainableBundle(student, lesion_head, discriminator)

    student_budget_seconds = args.total_hours * 3600 * (1 - args.teacher_fraction)
    log(f"PHASE 2: student distillation, budget {student_budget_seconds/3600:.2f}h")
    t_phase2_start = time.time()
    probe_student_config = AdaMMTrainingConfig(epochs=1, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, max_smoke_epochs=0)
    t0 = time.time()
    run_adamm_training(teacher, bundle, probe_student_train_loader, probe_student_val_loader, probe_student_config, run_id="student_probe", allow_full_run=True, on_step=on_step, history_csv_path=ARTIFACT_DIR / "student_training_history.csv")
    one_epoch_seconds = time.time() - t0
    remaining = max(0.0, student_budget_seconds - one_epoch_seconds)
    additional_epochs = max(0, int(remaining / max(one_epoch_seconds, 1)))
    student_epochs = 1 + additional_epochs
    log(f"Student: 1 probe epoch took {one_epoch_seconds/60:.1f} min -> training {student_epochs} total epochs within budget")

    student = AdaMMStudent(model_config)
    bundle = AdaMMTrainableBundle(student, lesion_head, discriminator)
    # Separate sampler instances for train vs val: usage_counts below is meant to report real
    # OPTIMIZER-UPDATE coverage (train steps only), not conflate it with validation forward passes.
    main_collate = _StudentCollate()  # fresh sampler, starts a clean round-robin at combination id 1 for the real run
    student_train_loader = torch.utils.data.DataLoader(_RealDataset(train_ids, student_train_tf, args.patch_size), batch_size=1, shuffle=True, collate_fn=main_collate)
    student_val_loader = torch.utils.data.DataLoader(_RealDataset(val_ids, student_val_tf, args.patch_size), batch_size=1, collate_fn=_StudentCollate())
    student_config = AdaMMTrainingConfig(epochs=student_epochs, model_config=model_config, checkpoint_dir=CHECKPOINT_DIR, checkpoint_every_n_steps=50, max_smoke_epochs=0)
    student_result = run_adamm_training(teacher, bundle, student_train_loader, student_val_loader, student_config, run_id="student_main", allow_full_run=True, on_step=on_step, history_csv_path=ARTIFACT_DIR / "student_training_history.csv")
    log(f"PHASE 2 done in {(time.time()-t_phase2_start)/60:.1f} min. Best val_loss={student_result['best_metric']:.4f}")
    ADAPTER_USAGE_PATH.write_text(json.dumps({"usage_counts": main_collate.sampler.usage_counts}, indent=2))
    log(f"Real per-combination optimizer-update counts (train+val steps, main run only) written to {ADAPTER_USAGE_PATH}: {main_collate.sampler.usage_counts}")

    summary = {
        "teacher_epochs": teacher_epochs, "teacher_best_val_loss": teacher_result["best_metric"],
        "student_epochs": student_epochs, "student_best_val_loss": student_result["best_metric"],
        "patch_size": args.patch_size, "total_hours_authorized": args.total_hours,
        "total_elapsed_hours": (time.time() - t_phase1_start) / 3600,
    }
    (ARTIFACT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"ALL DONE. Summary: {summary}")


if __name__ == "__main__":
    main()
