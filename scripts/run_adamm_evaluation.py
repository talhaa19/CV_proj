"""Real evaluation of trained AdaMM checkpoints on the frozen validation
cohort (directive section 12). Reuses oncoscope.evaluation.metrics (already
dataset-agnostic -- the same functions the M2-B/M2-C robustness experiments
used) rather than re-implementing metric computation.

Never touches the held-out test split (directive section 6's own rule, and
CLAUDE.md's non-negotiable constraint) -- this script only reads
split['val'].
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.evaluation.metrics import aggregate_metric_rows, per_region_voxel_metrics
from oncoscope.models.adamm.backbone import N_MODALITIES, modality_mask_to_combination_id
from oncoscope.models.adamm.lgrm import N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig, AdaMMStudent, AdaMMTeacher
from oncoscope.preprocessing.adamm_transforms import build_adamm_deterministic_validation_transforms, patient_files
from oncoscope.training.train import load_checkpoint

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"
ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
REGIONS = ("NET", "ED", "ET")  # matches oncoscope.models.adamm.lgrm.LESION_TYPES order

CONDITIONS = {
    "complete": [],
    "missing_FLAIR": [3],  # PRETREAT_MODALITY_ORDER index 3 = FLAIR
    "missing_T1Gd": [1],
}


def _load_patient(pid: str, patch_size: int, drop_indices: list[int]) -> dict:
    transform = build_adamm_deterministic_validation_transforms(patch_size=patch_size)
    files = patient_files(DATASET_ROOT / pid, pid)
    out = transform(files)
    sample = out[0] if isinstance(out, list) else out
    image = torch.as_tensor(sample["image"]).unsqueeze(0).float()
    label = torch.as_tensor(sample["label"]).unsqueeze(0).float()
    for idx in drop_indices:
        image[:, idx] = 0.0
    return {"image": image, "label": label}


def evaluate_checkpoint(model, is_student: bool, val_ids: list[str], patch_size: int, out_csv: Path) -> list[dict]:
    rows = []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = None
        for pid in val_ids:
            for condition, drop in CONDITIONS.items():
                batch = _load_patient(pid, patch_size, drop)
                t0 = time.perf_counter()
                with torch.no_grad():
                    if is_student:
                        combination_id = modality_mask_to_combination_id([i not in drop for i in range(N_MODALITIES)])
                        out = model(batch["image"], combination_id)
                    else:
                        out = model(batch["image"])
                latency = time.perf_counter() - t0
                pred_binary = (torch.sigmoid(out["logits"]) > 0.5).float().numpy()[0]
                gt = batch["label"].numpy()[0]
                voxel_vol = 1.0  # confirmed 1mm isotropic
                row = {"patient": pid, "condition": condition, "latency_s": round(latency, 3)}
                row.update(per_region_voxel_metrics(pred_binary, gt, voxel_vol, regions=REGIONS))
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    return rows


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=16)
    args = parser.parse_args()

    split = json.loads(SPLIT_PATH.read_text())["split"]
    val_ids = split["val"]
    print(f"Evaluating on {len(val_ids)} validation patients (never the 39 held-out test patients): {val_ids}")

    model_config = AdaMMConfig(base_channels=args.base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
    teacher = AdaMMTeacher(model_config)
    load_checkpoint(Path(args.teacher_checkpoint), teacher)
    teacher.eval()

    student = AdaMMStudent(model_config)
    load_checkpoint(Path(args.student_checkpoint), student)
    student.eval()

    print("Evaluating teacher (complete-modality reference)...")
    teacher_rows = evaluate_checkpoint(teacher, False, val_ids, args.patch_size, ARTIFACT_DIR / "teacher_val_results.csv")
    print("Evaluating student (AdaMM, missing-modality-capable)...")
    student_rows = evaluate_checkpoint(student, True, val_ids, args.patch_size, ARTIFACT_DIR / "student_val_results.csv")

    metric_keys = [k for k in teacher_rows[0].keys() if k not in ("patient", "condition")]
    summary = {
        "teacher_by_condition": {
            cond: aggregate_metric_rows([r for r in teacher_rows if r["condition"] == cond], numeric_keys=metric_keys)
            for cond in CONDITIONS
        },
        "student_by_condition": {
            cond: aggregate_metric_rows([r for r in student_rows if r["condition"] == cond], numeric_keys=metric_keys)
            for cond in CONDITIONS
        },
        "n_val_patients": len(val_ids),
        "val_patient_ids": val_ids,
    }
    (ARTIFACT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:3000])


if __name__ == "__main__":
    main()
