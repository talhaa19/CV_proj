"""M2-C audit-correction item #14: bounded CPU profiling of the distillation
training step, capped at 10 minutes wall-clock, real patches from real
val/train patients, both Arm B (control) and Arm C (distilled) configurations,
at patch sizes 32/48/64 where the budget allows.

This is PROFILING, not training: each configuration runs a handful of real
optimizer steps purely to measure per-step wall-clock and peak RSS. It does
not produce a trained model and makes no claim about convergence or GPU
behavior -- CPU numbers do not transfer directly to GPU throughput, but the
RELATIVE cost of Arm C vs Arm B (the extra teacher forward pass + distillation
loss) and of larger vs smaller patches should be directionally informative.

Self-stops (does not exceed the 10-minute budget) rather than running every
configuration unconditionally. Does NOT start the overnight CPU run the
directive mentions -- that requires separate authorization; this script only
measures and recommends.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # `python scripts/run_m2c_cpu_profiling.py` puts scripts/ on sys.path, not ROOT

import psutil
import torch
from monai.data import DataLoader, Dataset

from oncoscope.models.improved.distillation import build_teacher_student_pair
from oncoscope.models.improved.training import DistillationTrainingConfig, train_step
from oncoscope.preprocessing.transforms import build_distillation_training_transforms
IMAGES_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr"
LABELS_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "labelsTr"
CHECKPOINT_PATH = ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
SUBSET_MANIFEST = ROOT / "data" / "manifests" / "m2c_gpu_package_subset_manifest.json"
OUT_DIR = ROOT / "artifacts" / "m2c"
BUDGET_SECONDS = 10 * 60
STEPS_PER_CONFIG = 3  # small, real, timed steps per (arm, patch_size) combination

PATCH_SIZES = (32, 48, 64)
ARMS = ("control", "distilled")


def _profiling_patients(n: int = 2) -> list[str]:
    subset = json.loads(SUBSET_MANIFEST.read_text())
    return [e["patient_id"] for e in subset["train_included"][:n]]


def _files_for(patient_ids: list[str]) -> list[dict]:
    return [
        {"image": str(IMAGES_DIR / f"{pid}.nii.gz"), "label": str(LABELS_DIR / f"{pid}.nii.gz")}
        for pid in patient_ids
    ]


def _peak_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def profile_one_config(patch_size: int, arm: str, patient_ids: list[str]) -> dict:
    use_distillation = arm == "distilled"
    files = _files_for(patient_ids)
    ds = Dataset(files, transform=build_distillation_training_transforms(patch_size=patch_size))
    loader = DataLoader(ds, batch_size=1, num_workers=0)

    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    teacher, student = build_teacher_student_pair(student_init_state_dict=state_dict)
    teacher.model.load_state_dict(state_dict, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    config = DistillationTrainingConfig(epochs=1, use_distillation=use_distillation, amp=False)
    device = torch.device("cpu")

    step_seconds: list[float] = []
    peak_rss_before = _peak_rss_mb()
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= STEPS_PER_CONFIG:
            break
    if not batches:
        return {"patch_size": patch_size, "arm": arm, "error": "no real patient batches produced -- dataset/transform issue"}

    for i in range(STEPS_PER_CONFIG):
        batch = batches[i % len(batches)]
        t0 = time.perf_counter()
        train_step(teacher, student, batch, optimizer, config, device, scaler)
        step_seconds.append(time.perf_counter() - t0)
    peak_rss_after = _peak_rss_mb()

    return {
        "patch_size": patch_size,
        "arm": arm,
        "n_steps_measured": len(step_seconds),
        "mean_seconds_per_step": sum(step_seconds) / len(step_seconds),
        "min_seconds_per_step": min(step_seconds),
        "max_seconds_per_step": max(step_seconds),
        "peak_rss_mb_before": round(peak_rss_before, 1),
        "peak_rss_mb_after": round(peak_rss_after, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patient_ids = _profiling_patients()
    print(f"Profiling patients: {patient_ids}")
    print(f"Budget: {BUDGET_SECONDS}s, {STEPS_PER_CONFIG} steps per (arm, patch_size) configuration")

    results = []
    budget_start = time.perf_counter()
    stopped_early = False
    for patch_size in PATCH_SIZES:
        for arm in ARMS:
            elapsed = time.perf_counter() - budget_start
            if elapsed > BUDGET_SECONDS - 30:  # leave margin for one more config
                print(f"STOPPING: {elapsed:.0f}s elapsed, within 30s of the {BUDGET_SECONDS}s budget. "
                      f"Skipping patch_size={patch_size} arm={arm} and anything after it.")
                stopped_early = True
                break
            print(f"Profiling patch_size={patch_size} arm={arm} ...")
            try:
                result = profile_one_config(patch_size, arm, patient_ids)
            except (RuntimeError, MemoryError) as e:
                result = {"patch_size": patch_size, "arm": arm, "error": f"{type(e).__name__}: {e}"}
            results.append(result)
            print(" ->", result)
        if stopped_early:
            break

    total_elapsed = time.perf_counter() - budget_start
    out = {
        "results": results,
        "profiling_patients": patient_ids,
        "steps_per_config": STEPS_PER_CONFIG,
        "budget_seconds": BUDGET_SECONDS,
        "total_elapsed_seconds": round(total_elapsed, 1),
        "stopped_early_for_budget": stopped_early,
        "device": "cpu",
        "note": (
            "CPU profiling only -- no GPU in this environment. These numbers do not transfer "
            "directly to Colab T4 throughput; they establish the RELATIVE cost of arm=distilled "
            "vs arm=control and of larger vs smaller patches, not absolute GPU timing."
        ),
    }
    out_path = OUT_DIR / "m2c_cpu_profiling_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    print(f"Total wall-clock used: {total_elapsed:.0f}s of {BUDGET_SECONDS}s budget.")

    # Recommend an equal-step overnight CPU run only if the measured numbers make it practical --
    # never start it here (needs separate authorization).
    successful = [r for r in results if "error" not in r]
    if successful:
        slowest = max(successful, key=lambda r: r["mean_seconds_per_step"])
        patients_available = 123  # train_included count, see data/manifests/m2c_gpu_package_subset_manifest.json
        seconds_per_epoch_estimate = slowest["mean_seconds_per_step"] * patients_available
        hours_per_epoch_estimate = seconds_per_epoch_estimate / 3600
        print(f"\nSlowest measured configuration: patch_size={slowest['patch_size']} arm={slowest['arm']}, "
              f"{slowest['mean_seconds_per_step']:.2f}s/step.")
        print(f"Extrapolated (not measured) estimate for one full epoch over all {patients_available} "
              f"train_included patients at that configuration: ~{hours_per_epoch_estimate:.1f} hours.")
        if hours_per_epoch_estimate > 2:
            print("RECOMMENDATION: an equal-step overnight CPU run does NOT look practical at this patch "
                  "size on this machine -- estimated single-epoch cost alone exceeds a couple of hours. "
                  "GPU execution (the notebook) remains the realistic path.")
        else:
            print("RECOMMENDATION: an equal-step overnight CPU run MAY be practical at this patch size -- "
                  "estimated single-epoch cost is a couple of hours or less. Still requires separate "
                  "explicit authorization before starting; this script does not start it.")
    else:
        print("\nNo successful profiling configurations -- cannot make a recommendation.")


if __name__ == "__main__":
    main()
