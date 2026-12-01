"""M2-B Task 3: bounded CPU robustness experiments on the pretrained SegResNet
reference checkpoint. Val-split patients only (never test). Tracks cumulative
wall-clock against the approved 60-minute inference budget and stops issuing
new inference calls once the remaining budget would be exceeded.

Real experiment, real data, real checkpoint -- no synthetic segmentation
masks. Results are overlap-uncertain (see docs/research/checkpoint_acquisition_m2b.md).

NOTE on PRIOR_SESSION_INFERENCE_SECONDS: an earlier run of this script (hosted
in a Claude Code process that was externally terminated mid-run, not by this
script) completed 16 real inferences across BRATS_004/006/007 before dying.
Because the original version of this script only wrote CSV/JSON at the very
end of the loop, none of those 16 results were persisted -- they are real
compute that was spent but produced no usable evidence. This version writes
each row to disk immediately after it's computed specifically so this can't
happen again. PRIOR_SESSION_INFERENCE_SECONDS records that lost wall-clock
(measured from this project's own timestamped artifacts: corrupted-input
file mtimes span 08:49:xx-09:13:xx, see artifacts/m2b/corrupted_inputs/,
plus ~168s of separate manual/pytest inference runs earlier in the same
session) so this run's self-stop budget check reflects TRUE session-
cumulative inference compute, not just this process's own clock.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from oncoscope.evaluation.metrics import dice_per_channel, hausdorff95_per_channel
from oncoscope.inference.predict import CheckpointRegistry, MSD_BRAIN_MODALITY_ORDER, run_inference
from oncoscope.preprocessing.transforms import convert_msd_brain_label_to_tc_wt_et

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data" / "checkpoints" / "monai_brats_mri_segmentation" / "model.pt"
IMAGES_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "imagesTr"
LABELS_DIR = ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour" / "labelsTr"
OUT_DIR = ROOT / "artifacts" / "m2b"
BUDGET_SECONDS = 60 * 60
PRIOR_SESSION_INFERENCE_SECONDS = 1608  # ~26.8 min; see module docstring

# Reduced from the original 3-patient plan to 2 patients given
# PRIOR_SESSION_INFERENCE_SECONDS already consumed -- disclosed, not hidden.
# First 2 val-split patients (data/manifests/msd_task01_splits.json),
# smallest-ID-first deterministic pick within the val set.
VAL_SUBSET = ["BRATS_004", "BRATS_006"]

REGIONS = ["TC", "WT", "ET"]


def load_label(patient_id: str) -> np.ndarray:
    label_img = nib.load(str(LABELS_DIR / f"{patient_id}.nii.gz"))
    raw = np.asarray(label_img.dataobj)
    return convert_msd_brain_label_to_tc_wt_et(raw)  # (3, H, W, D)


def corrupt_gaussian_noise(image_path: Path, tmp_dir: Path, sigma: float = 25.0) -> Path:
    out = tmp_dir / f"{image_path.stem}_noisy.nii.gz"
    if out.exists():
        return out  # reuse artifact from the earlier (interrupted) run -- same seed, deterministic
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    rng = np.random.default_rng(42)
    noisy = data + rng.normal(0, sigma, size=data.shape).astype(np.float32)
    nib.save(nib.Nifti1Image(noisy, img.affine), str(out))
    return out


def corrupt_bias_field(image_path: Path, tmp_dir: Path) -> Path:
    """Simple multiplicative low-frequency bias field -- a smooth gradient
    ramp, not a clinically-fitted field. Labeled as a simulated artifact."""
    out = tmp_dir / f"{image_path.stem}_biasfield.nii.gz"
    if out.exists():
        return out
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    h, w, d, c = data.shape
    xx, yy, zz = np.meshgrid(np.linspace(0.7, 1.3, h), np.linspace(0.7, 1.3, w), np.linspace(0.7, 1.3, d), indexing="ij")
    field = (xx * yy * zz) ** (1 / 3)
    biased = data * field[..., None]
    nib.save(nib.Nifti1Image(biased.astype(np.float32), img.affine), str(out))
    return out


def corrupt_reduced_resolution(image_path: Path, tmp_dir: Path, factor: int = 2) -> Path:
    """Simulated reduced resolution: downsample then upsample (nearest) each
    modality independently, producing real blocky resampling artifacts."""
    out = tmp_dir / f"{image_path.stem}_lowres.nii.gz"
    if out.exists():
        return out
    img = nib.load(str(image_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    down = data[::factor, ::factor, ::factor, :]
    up = np.repeat(np.repeat(np.repeat(down, factor, axis=0), factor, axis=1), factor, axis=2)
    up = up[: data.shape[0], : data.shape[1], : data.shape[2], :]
    if up.shape != data.shape:
        pad = [(0, data.shape[i] - up.shape[i]) for i in range(3)] + [(0, 0)]
        up = np.pad(up, pad, mode="edge")
    nib.save(nib.Nifti1Image(up.astype(np.float32), img.affine), str(out))
    return out


def missing_modality_paths(image_path: Path, drop: list[str], tmp_dir: Path) -> dict[str, Path]:
    img = None
    data = None
    paths = {}
    for i, name in enumerate(MSD_BRAIN_MODALITY_ORDER):
        if name in drop:
            continue
        p = tmp_dir / f"{image_path.stem}_{name}.nii.gz"
        if not p.exists():
            if img is None:
                img = nib.load(str(image_path))
                data = np.asarray(img.dataobj, dtype=np.float32)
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


FIELDNAMES = (
    ["patient", "condition", "missing_modalities", "latency_s"]
    + [f"{r}_{m}" for r in REGIONS for m in ("dice", "hd95_mm", "iou", "precision", "recall", "fp_volume_mm3", "fn_volume_mm3")]
)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "corrupted_inputs"
    tmp_dir.mkdir(exist_ok=True)

    csv_path = OUT_DIR / "robustness_baseline_results.csv"
    json_path = OUT_DIR / "robustness_baseline_results.json"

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

    csv_file = open(csv_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    writer.writeheader()
    csv_file.flush()

    stopped_early = False
    try:
        for patient_id in VAL_SUBSET:
            image_path = IMAGES_DIR / f"{patient_id}.nii.gz"
            gt = load_label(patient_id)
            voxel_volume_mm3 = 1.0  # msd_task01_patient_manifest.json: spacing (1,1,1)

            for cond_name, make_kwargs in conditions:
                elapsed_this_run = time.perf_counter() - budget_start
                true_cumulative = PRIOR_SESSION_INFERENCE_SECONDS + elapsed_this_run
                if true_cumulative > BUDGET_SECONDS - 90:  # leave margin for one more run
                    print(f"STOPPING: true cumulative inference time {true_cumulative:.0f}s "
                          f"(prior session {PRIOR_SESSION_INFERENCE_SECONDS}s + this run {elapsed_this_run:.0f}s) "
                          f"is within 90s of the {BUDGET_SECONDS}s budget. Skipping remaining conditions.")
                    stopped_early = True
                    raise StopIteration

                CheckpointRegistry.clear()
                kwargs = make_kwargs(image_path, tmp_dir)
                t0 = time.perf_counter()
                result = run_inference(checkpoint_path=CHECKPOINT, **kwargs)
                metrics = evaluate(result, gt, voxel_volume_mm3)
                metrics.update({"patient": patient_id, "condition": cond_name, "missing_modalities": ",".join(result.missing_modalities)})
                rows.append(metrics)
                writer.writerow(metrics)
                csv_file.flush()  # persist this row immediately -- a crash must not lose completed work again
                json_path.write_text(json.dumps(
                    {"rows": rows, "elapsed_this_run_seconds": time.perf_counter() - budget_start,
                     "prior_session_inference_seconds": PRIOR_SESSION_INFERENCE_SECONDS,
                     "budget_seconds": BUDGET_SECONDS, "val_subset": VAL_SUBSET, "complete": False}, indent=2))
                print(patient_id, cond_name, "WT_dice=", metrics["WT_dice"], "latency_s=", metrics["latency_s"],
                      f"(this-run elapsed {time.perf_counter() - budget_start:.0f}s, step took {time.perf_counter() - t0:.0f}s)")
    except StopIteration:
        pass
    finally:
        csv_file.close()

    elapsed_this_run = time.perf_counter() - budget_start
    true_cumulative = PRIOR_SESSION_INFERENCE_SECONDS + elapsed_this_run
    print(f"\nThis run's wall-clock: {elapsed_this_run:.1f}s. "
          f"True session-cumulative inference wall-clock: {true_cumulative:.1f}s of {BUDGET_SECONDS}s budget.")

    json_path.write_text(json.dumps(
        {"rows": rows, "elapsed_this_run_seconds": elapsed_this_run,
         "prior_session_inference_seconds": PRIOR_SESSION_INFERENCE_SECONDS,
         "true_cumulative_inference_seconds": true_cumulative,
         "budget_seconds": BUDGET_SECONDS, "val_subset": VAL_SUBSET,
         "stopped_early_for_budget": stopped_early, "complete": True}, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
