"""Real-data CPU training benchmark for AdaMM at 64^3, 96^3, and (budget
permitting) a larger patch -- directive's deadline-override section 3:
"Benchmark actual real-data training at 64^3, 96^3 and native resolution,
where architecturally compatible." Uses genuine patients from the frozen
train split, not synthetic tensors (scripts/run_adamm_feasibility_probe.py
already covered the synthetic-tensor case at the paper's native resolution).

Memory-safety note (same as the synthetic probe): this machine runs other
concurrent sessions. A 6GB RSS ceiling is checked before attempting each
larger size.
"""
from __future__ import annotations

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
from oncoscope.models.adamm.lgrm import LesionPresenceHead, N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher, joint_loss
from oncoscope.preprocessing.adamm_transforms import build_adamm_training_transforms, patient_files

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"
MEMORY_CEILING_BYTES = 6 * 1024 ** 3
OUT_PATH = ROOT / "artifacts" / "adamm_cpu" / "real_data_benchmark.json"
CANDIDATE_PATCH_SIZES = [64, 96, 128]
N_STEPS_PER_SIZE = 3
N_PATIENTS_TO_SAMPLE = 2  # keeps this bounded; full-cohort throughput is extrapolated from these


def current_rss_bytes() -> int:
    return psutil.Process().memory_info().rss


def load_real_batches(patient_ids: list[str], patch_size: int, n: int) -> list[dict]:
    transform = build_adamm_training_transforms(patch_size=patch_size)
    batches = []
    for pid in patient_ids:
        files = patient_files(DATASET_ROOT / pid, pid)
        out = transform(files)
        sample = out[0] if isinstance(out, list) else out
        image = torch.as_tensor(sample["image"]).unsqueeze(0).float()
        label = torch.as_tensor(sample["label"]).unsqueeze(0).float()
        batches.append({"image": image, "label": label})
        if len(batches) >= n:
            break
    return batches


def benchmark_patch_size(patch_size: int, patient_ids: list[str], base_channels: int = 16) -> dict:
    torch.set_num_threads(4)
    config = AdaMMConfig(base_channels=base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(config)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    student = AdaMMStudent(config)
    lesion_channels = teacher.encoder.bottleneck_channels // 2
    lesion_head = LesionPresenceHead(in_channels=lesion_channels)
    discriminator = BottleneckDiscriminator(channels=teacher.encoder.bottleneck_channels)
    optimizer = torch.optim.Adam(
        list(student.parameters()) + list(lesion_head.parameters()) + list(discriminator.parameters()), lr=1e-4
    )

    t_load_start = time.perf_counter()
    batches = load_real_batches(patient_ids, patch_size, N_PATIENTS_TO_SAMPLE)
    load_time = time.perf_counter() - t_load_start
    if not batches:
        return {"patch_size": patch_size, "error": "no real batches produced"}

    combination_id = modality_mask_to_combination_id([True, True, True, True])  # complete-modality step; missing-modality steps are exercised separately in training
    step_times, losses = [], []
    rss_before = current_rss_bytes()
    for i in range(N_STEPS_PER_SIZE):
        batch = batches[i % len(batches)]
        x_missing = batch["image"].clone()
        x_missing[:, 0] = 0.0  # simulate one missing modality for a representative (not complete-only) step
        t0 = time.perf_counter()
        optimizer.zero_grad()
        with torch.no_grad():
            teacher_out = teacher(batch["image"])
        student_out = student(x_missing, modality_mask_to_combination_id([False, True, True, True]))
        out = joint_loss(teacher_out, student_out, lesion_head, discriminator, batch["label"], config)
        out.total.backward()
        optimizer.step()
        step_times.append(time.perf_counter() - t0)
        losses.append(out.total.item())
    rss_after = current_rss_bytes()

    return {
        "patch_size": patch_size,
        "n_real_patients_used": len(batches),
        "data_load_seconds_for_all_batches": load_time,
        "mean_step_seconds": sum(step_times) / len(step_times),
        "min_step_seconds": min(step_times),
        "max_step_seconds": max(step_times),
        "rss_before_mb": rss_before / 1e6,
        "rss_after_mb": rss_after / 1e6,
        "losses": losses,
    }


def main() -> None:
    if not SPLIT_PATH.exists():
        print(f"ERROR: {SPLIT_PATH} does not exist -- run scripts/run_adamm_dataset_validation.py first.")
        sys.exit(1)
    split = json.loads(SPLIT_PATH.read_text())["split"]
    train_ids = split["train"][:N_PATIENTS_TO_SAMPLE]
    print(f"Using real train patients: {train_ids}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = []
    aborted_reason = None
    for patch_size in CANDIDATE_PATCH_SIZES:
        rss_now = current_rss_bytes()
        if rss_now > MEMORY_CEILING_BYTES:
            aborted_reason = f"aborted before patch_size={patch_size}: RSS {rss_now/1e9:.2f}GB already exceeds the {MEMORY_CEILING_BYTES/1e9:.0f}GB ceiling"
            print(aborted_reason, flush=True)
            break
        print(f"Benchmarking real-data patch_size={patch_size} ...", flush=True)
        try:
            r = benchmark_patch_size(patch_size, train_ids)
        except (MemoryError, RuntimeError) as exc:
            aborted_reason = f"patch_size={patch_size} raised {type(exc).__name__}: {exc}"
            print(aborted_reason, flush=True)
            break
        results.append(r)
        print(f"  -> {r}", flush=True)
        OUT_PATH.write_text(json.dumps({"results": results, "aborted_reason": aborted_reason, "complete": False}, indent=2))

    OUT_PATH.write_text(json.dumps({"results": results, "aborted_reason": aborted_reason, "complete": aborted_reason is None}, indent=2))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
