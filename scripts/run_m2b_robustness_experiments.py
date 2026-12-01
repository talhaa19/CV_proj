"""M2-B Task 3: bounded CPU robustness experiments on the pretrained SegResNet
reference checkpoint. Val-split patients only (never test). Tracks cumulative
wall-clock against the approved 60-minute inference budget and stops issuing
new inference calls once the remaining budget would be exceeded.

Real experiment, real data, real checkpoint -- no synthetic segmentation
masks. Results are overlap-uncertain (see docs/research/checkpoint_acquisition_m2b.md).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from oncoscope.evaluation.metrics import dice_per_channel, false_positive_volume, hausdorff95_per_channel, safe_mean
from oncoscope.inference.predict import CheckpointRegistry, MSD_BRAIN_MODALITY_ORDER, run_inference
from oncoscope.preprocessing.transforms import convert_msd_brain_label_to_tc_wt_et

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
IMAGES_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr"
LABELS_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "labelsTr"
OUT_DIR = ROOT / "artifacts" / "m2b"
BUDGET_SECONDS = 60 * 60

# First 3 val-split patients (data/manifests/msd_task01_splits.json), chosen
# for coverage: smallest-ID-first deterministic pick within the val set,
# documented here rather than cherry-picked for favorable results.
VAL_SUBSET = ["BRATS_004", "BRATS_006", "BRATS_007"]

REGIONS = ["TC", "WT", "ET"]


def load_label(patient_id: str) -> np.ndarray:
    label_img = nib.load(str(LABELS_DIR / f"{patient_id}.nii.gz"))
    raw = np.asarray(label_img.dataobj)
    return convert_msd_brain_label_to_tc_wt_et(raw)  # (3, H, W, D)


def corrupt_gaussian_noise(image_path: Path, tmp_dir: Path, sigma: float = 25.0) -> Path:
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    rng = np.random.default_rng(42)
    noisy = data + rng.normal(0, sigma, size=data.shape).astype(np.float32)
    out = tmp_dir / f"{image_path.stem}_noisy.nii.gz"
    nib.save(nib.Nifti1Image(noisy, img.affine), str(out))
    return out


def corrupt_bias_field(image_path: Path, tmp_dir: Path) -> Path:
    """Simple multiplicative low-frequency bias field -- a smooth gradient
    ramp, not a clinically-fitted field. Labeled as a simulated artifact."""
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    h, w, d, c = data.shape
    xx, yy, zz = np.meshgrid(np.linspace(0.7, 1.3, h), np.linspace(0.7, 1.3, w), np.linspace(0.7, 1.3, d), indexing="ij")
    field = (xx * yy * zz) ** (1 / 3)
    biased = data * field[..., None]
    out = tmp_dir / f"{image_path.stem}_biasfield.nii.gz"
    nib.save(nib.Nifti1Image(biased.astype(np.float32), img.affine), str(out))
    return out


def corrupt_reduced_resolution(image_path: Path, tmp_dir: Path, factor: int = 2) -> Path:
    """Simulated reduced resolution: downsample then upsample (nearest) each
    modality independently, producing real blocky resampling artifacts."""
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    down = data[::factor, ::factor, ::factor, :]
    up = np.repeat(np.repeat(np.repeat(down, factor, axis=0), factor, axis=1), factor, axis=2)
    up = up[: data.shape[0], : data.shape[1], : data.shape[2], :]
    if up.shape != data.shape:
        pad = [(0, data.shape[i] - up.shape[i]) for i in range(3)] + [(0, 0)]
        up = np.pad(up, pad, mode="edge")
    out = tmp_dir / f"{image_path.stem}_lowres.nii.gz"
    nib.save(nib.Nifti1Image(up.astype(np.float32), img.affine), str(out))
    return out


def missing_modality_paths(image_path: Path, drop: list[str], tmp_dir: Path) -> dict[str, Path]:
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    paths = {}
    for i, name in enumerate(MSD_BRAIN_MODALITY_ORDER):
        if name in drop:
            continue
        p = tmp_dir / f"{image_path.stem}_{name}.nii.gz"
        nib.save(nib.Nifti1Image(data[..., i], img.affine), str(p))
        paths[name] = p
    return paths


def evaluate(result, gt_multichannel: np.ndarray, voxel_volume_mm3: float) -> dict:
    pred = torch.from_numpy(result.binary_masks).unsqueeze(0).float()
    gt = torch.from_numpy(gt_multichannel).unsqueeze(0).float()
    dice = dice_per_channel(pred, gt)[0]
    hd95 = hausdorff95_per_channel(pred, gt)[0]
    out = {"latency_s": round(result.latency_seconds, 2)}
    for i, region in enumerate(REGIONS):
        p = result.binary_masks[i].astype(bool)
        g = gt_multichannel[i].astype(bool)
        tp = int((p & g).sum())
        fp_vox = int((p & ~g).sum())
        fn_vox = int((~p & g).sum())
        precision = tp / (tp + fp_vox) if (tp + fp_vox) > 0 else float("nan")
        recall = tp / (tp + fn_vox) if (tp + fn_vox) > 0 else float("nan")
        union = int((p | g).sum())
        iou = tp / union if union > 0 else float("nan")
        out[f"{region}_dice"] = float(dice[i])
        out[f"{region}_hd95_mm"] = float(hd95[i])
        out[f"{region}_iou"] = iou
        out[f"{region}_precision"] = precision
        out[f"{region}_recall"] = recall
        out[f"{region}_fp_volume_mm3"] = fp_vox * voxel_volume_mm3
        out[f"{region}_fn_volume_mm3"] = fn_vox * voxel_volume_mm3
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "corrupted_inputs"
    tmp_dir.mkdir(exist_ok=True)

    budget_start = time.perf_counter()
    rows = []

    conditions = [
        ("complete", lambda img, tmp: {"image_path": img}),
        ("missing_FLAIR", lambda img, tmp: {"modality_paths": missing_modality_paths(img, ["FLAIR"], tmp)}),
        ("missing_T1gd_T2w", lambda img, tmp: {"modality_paths": missing_modality_paths(img, ["T1gd", "T2w"], tmp)}),
        ("gaussian_noise", lambda img, tmp: {"image_path": corrupt_gaussian_noise(img, tmp)}),
        ("bias_field", lambda img, tmp: {"image_path": corrupt_bias_field(img, tmp)}),
        ("reduced_resolution", lambda img, tmp: {"image_path": corrupt_reduced_resolution(img, tmp)}),
    ]

    for patient_id in VAL_SUBSET:
        image_path = IMAGES_DIR / f"{patient_id}.nii.gz"
        gt = load_label(patient_id)
        voxel_volume_mm3 = 1.0  # msd_task01_patient_manifest.json: spacing (1,1,1)

        for cond_name, make_kwargs in conditions:
            elapsed = time.perf_counter() - budget_start
            if elapsed > BUDGET_SECONDS - 90:  # leave margin for one more run
                print(f"STOPPING: {elapsed:.0f}s elapsed, within 90s of {BUDGET_SECONDS}s budget. "
                      f"Skipping remaining conditions.")
                break

            CheckpointRegistry.clear()
            kwargs = make_kwargs(image_path, tmp_dir)
            result = run_inference(checkpoint_path=CHECKPOINT, **kwargs)
            metrics = evaluate(result, gt, voxel_volume_mm3)
            metrics.update({"patient": patient_id, "condition": cond_name, "missing_modalities": ",".join(result.missing_modalities)})
            rows.append(metrics)
            print(patient_id, cond_name, "WT_dice=", metrics["WT_dice"], "latency_s=", metrics["latency_s"])
        else:
            continue
        break

    total_elapsed = time.perf_counter() - budget_start
    print(f"\nTotal inference-experiment wall-clock: {total_elapsed:.1f}s of {BUDGET_SECONDS}s budget")

    csv_path = OUT_DIR / "robustness_baseline_results.csv"
    json_path = OUT_DIR / "robustness_baseline_results.json"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    json_path.write_text(json.dumps({"rows": rows, "total_wall_clock_seconds": total_elapsed, "budget_seconds": BUDGET_SECONDS, "val_subset": VAL_SUBSET}, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
