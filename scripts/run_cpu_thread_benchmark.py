"""CPU-overnight directive section 3: compare 3-thread vs 4-thread
torch.set_num_threads configurations on a real training step, and record
oneDNN/MKLDNN availability and CUDA-absence as hard facts rather than
assumptions. Bounded to a couple of minutes -- a handful of real steps per
thread count at one representative patch size (48, the middle of the
32/48/64 sweep already profiled in scripts/run_m2c_cpu_profiling.py),
distilled arm (the more expensive of the two, so the comparison reflects
the costlier real workload).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from monai.data import DataLoader, Dataset

from oncoscope.models.improved.distillation import build_teacher_student_pair
from oncoscope.models.improved.training import DistillationTrainingConfig, train_step
from oncoscope.preprocessing.transforms import build_distillation_training_transforms

IMAGES_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr"
LABELS_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "labelsTr"
CHECKPOINT_PATH = ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
SUBSET_MANIFEST = ROOT / "data" / "manifests" / "m2c_gpu_package_subset_manifest.json"
OUT_DIR = ROOT / "artifacts" / "overnight_cpu"
STEPS_PER_CONFIG = 4
PATCH_SIZE = 48


def _profiling_patients(n: int = 1) -> list[str]:
    subset = json.loads(SUBSET_MANIFEST.read_text())
    return [e["patient_id"] for e in subset["train_included"][:n]]


def _files_for(patient_ids: list[str]) -> list[dict]:
    return [{"image": str(IMAGES_DIR / f"{pid}.nii.gz"), "label": str(LABELS_DIR / f"{pid}.nii.gz")} for pid in patient_ids]


def _make_batches(patient_ids: list[str], n: int) -> list[dict]:
    ds = Dataset(_files_for(patient_ids), transform=build_distillation_training_transforms(patch_size=PATCH_SIZE))
    loader = DataLoader(ds, batch_size=1, num_workers=0)
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= n:
            break
    return batches


def benchmark_thread_count(n_threads: int, batches: list[dict]) -> dict:
    # torch.set_num_interop_threads() can only be called once per process (before any
    # parallel work starts) -- confirmed by hitting its RuntimeError on a second call
    # while writing this script. Only intra-op threads (set_num_threads, safely
    # resettable any time) are varied across configs; interop stays at its default.
    torch.set_num_threads(n_threads)

    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    teacher, student = build_teacher_student_pair(student_init_state_dict=state_dict)
    teacher.model.load_state_dict(state_dict, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    config = DistillationTrainingConfig(epochs=1, use_distillation=True, amp=False)
    device = torch.device("cpu")

    step_seconds = []
    for i in range(STEPS_PER_CONFIG):
        batch = batches[i % len(batches)]
        t0 = time.perf_counter()
        train_step(teacher, student, batch, optimizer, config, device, scaler)
        step_seconds.append(time.perf_counter() - t0)

    return {
        "n_threads_compute": n_threads,
        "torch_get_num_threads": torch.get_num_threads(),
        "mean_seconds_per_step": sum(step_seconds) / len(step_seconds),
        "min_seconds_per_step": min(step_seconds),
        "max_seconds_per_step": max(step_seconds),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    facts = {
        "cuda_available": torch.cuda.is_available(),
        "mkldnn_available": torch.backends.mkldnn.is_available(),
        "cpu_capability": str(torch.backends.cpu.get_cpu_capability()) if hasattr(torch.backends, "cpu") else "unknown",
        "torch_version": torch.__version__,
        "default_num_threads": torch.get_num_threads(),
        "default_num_interop_threads": torch.get_num_interop_threads(),
    }
    print("Hard facts:", json.dumps(facts, indent=2))
    assert facts["cuda_available"] is False, "this benchmark must run CPU-only; refusing to proceed if CUDA is somehow available here"

    patient_ids = _profiling_patients()
    print(f"Benchmark patient: {patient_ids}, patch_size={PATCH_SIZE}, steps_per_config={STEPS_PER_CONFIG}")
    batches = _make_batches(patient_ids, STEPS_PER_CONFIG)
    if not batches:
        raise RuntimeError("no real batches produced -- cannot benchmark")

    results = []
    for n_threads in (3, 4):
        print(f"Benchmarking n_threads={n_threads} ...")
        r = benchmark_thread_count(n_threads, batches)
        print(" ->", r)
        results.append(r)

    best = min(results, key=lambda r: r["mean_seconds_per_step"])
    out = {
        "hard_facts": facts,
        "patch_size_used": PATCH_SIZE,
        "arm_used": "distilled",
        "results": results,
        "recommendation": f"n_threads={best['n_threads_compute']} ({best['mean_seconds_per_step']:.3f}s/step, "
        f"vs {[r for r in results if r is not best][0]['mean_seconds_per_step']:.3f}s/step for the other configuration)",
    }
    out_path = OUT_DIR / "cpu_thread_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    print(out["recommendation"])


if __name__ == "__main__":
    main()
