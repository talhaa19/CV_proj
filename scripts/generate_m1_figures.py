"""M1 Task 4 visual evidence: real patient samples only, saved under
artifacts/m1/. Per-patient figures (modalities grid, overlays) scan a small
candidate set directly so they don't have to wait on the full 484-patient
pipeline; the two dataset-wide distribution figures read
data/manifests/m1_tumor_stats.json, produced by run_m1_data_pipeline.py, and
are skipped with a clear message if that hasn't finished yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a plain script, not -m

import nibabel as nib
import numpy as np

from oncoscope.evaluation.visualize import (
    plot_modalities_grid,
    plot_tri_planar_overlay,
    plot_tumor_class_distribution,
    plot_tumor_volume_distribution,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "m1"
MODALITY_ORDER = ["FLAIR", "T1w", "t1gd", "T2w"]
TUMOR_LABELS = {1, 2, 3}


def pick_patient_with_most_tumor(n_candidates: int = 20) -> str:
    images_dir = DATASET_DIR / "imagesTr"
    labels_dir = DATASET_DIR / "labelsTr"
    candidates = sorted(images_dir.glob("BRATS_*.nii.gz"))[:n_candidates]
    best_id, best_count = None, -1
    for image_path in candidates:
        pid = image_path.stem.replace(".nii", "")
        label_path = labels_dir / image_path.name
        label_data = nib.load(str(label_path)).get_fdata(dtype=np.float32)
        count = int(np.isin(label_data, list(TUMOR_LABELS)).sum())
        if count > best_count:
            best_id, best_count = pid, count
    return best_id


def generate_per_patient_figures(patient_id: str) -> list[Path]:
    image_path = DATASET_DIR / "imagesTr" / f"{patient_id}.nii.gz"
    label_path = DATASET_DIR / "labelsTr" / f"{patient_id}.nii.gz"
    image = nib.load(str(image_path)).get_fdata(dtype=np.float32)  # (240, 240, 155, 4)
    label = nib.load(str(label_path)).get_fdata(dtype=np.float32)  # (240, 240, 155)

    tumor_voxels_per_slice = np.isin(label, list(TUMOR_LABELS)).sum(axis=(0, 1))
    best_slice = int(np.argmax(tumor_voxels_per_slice))

    outputs = []

    modality_slices = {name: image[:, :, best_slice, i] for i, name in enumerate(MODALITY_ORDER)}
    outputs.append(
        plot_modalities_grid(
            modality_slices, ARTIFACTS_DIR / f"{patient_id}_modalities.png",
            title=f"{patient_id} -- 4 MRI modalities, axial slice {best_slice}",
        )
    )

    i, j, k = image.shape[0] // 2, image.shape[1] // 2, best_slice
    # center the tri-planar view on the tumor's centroid within this slice, not the volume's geometric center
    ys, xs = np.where(np.isin(label[:, :, best_slice], list(TUMOR_LABELS)))
    if len(xs) > 0:
        i, j = int(np.mean(ys)), int(np.mean(xs))
    outputs.append(
        plot_tri_planar_overlay(
            image[:, :, :, MODALITY_ORDER.index("T1gd") if "T1gd" in MODALITY_ORDER else 2],
            label, (i, j, k), ARTIFACTS_DIR / f"{patient_id}_tri_planar_overlay.png",
            title=f"{patient_id} -- ground-truth tumor overlay (axial/sagittal/coronal)",
        )
    )
    return outputs


def generate_dataset_wide_figures() -> list[Path]:
    stats_path = MANIFEST_DIR / "m1_tumor_stats.json"
    if not stats_path.exists():
        print(f"SKIPPED dataset-wide figures: {stats_path} does not exist yet (full pipeline still running).")
        return []

    tumor_stats = json.loads(stats_path.read_text())
    outputs = []

    total_label_counts = {"edema": 0, "non-enhancing tumor": 0, "enhancing tumour": 0}
    name_by_label = {1: "edema", 2: "non-enhancing tumor", 3: "enhancing tumour"}
    for stats in tumor_stats.values():
        for label_val, name in name_by_label.items():
            total_label_counts[name] += stats["label_counts"].get(str(label_val), stats["label_counts"].get(label_val, 0))

    outputs.append(
        plot_tumor_class_distribution(
            total_label_counts, ARTIFACTS_DIR / "tumor_class_distribution.png",
            title=f"Voxel counts by tumor subregion, N={len(tumor_stats)} patients (MSD Task01_BrainTumour)",
        )
    )

    volumes = [s["tumor_volume_mm3"] for s in tumor_stats.values()]
    outputs.append(
        plot_tumor_volume_distribution(
            volumes, ARTIFACTS_DIR / "tumor_volume_distribution.png",
            title=f"Total tumor volume distribution, N={len(volumes)} patients (MSD Task01_BrainTumour)",
        )
    )
    return outputs


def main() -> None:
    patient_id = pick_patient_with_most_tumor()
    print(f"selected {patient_id} (largest tumor among the first 20 patients scanned) for per-patient figures")
    per_patient = generate_per_patient_figures(patient_id)
    dataset_wide = generate_dataset_wide_figures()

    print("generated figures:")
    for p in per_patient + dataset_wide:
        print(" ", p)


if __name__ == "__main__":
    main()
