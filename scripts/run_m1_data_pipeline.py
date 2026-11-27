"""M1 real-data pipeline: build the patient manifest from the real MSD
Task01_BrainTumour data, run integrity checks against every labeled patient,
compute dataset statistics, and freeze a stratified 70/15/15 split.

Reads only the 484 labeled patients (imagesTr + labelsTr). The 266 entries
in imagesTs are MSD's own unlabeled challenge-test images and are never
touched here, per the project's own non-negotiable constraint. Verified
facts this script relies on (read directly from dataset.json and a spot
check of BRATS_001, not assumed): modality order FLAIR/T1w/t1gd/T2w as
channels 0-3 of a single combined 4D NIfTI per patient; labels
0=background/1=edema/2=non-enhancing/3=enhancing; 1x1x1mm isotropic spacing;
numTraining=484, numTest=266, both matching actual file counts on disk.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a plain script, not -m

import nibabel as nib
import numpy as np

from oncoscope.data_acquisition.manifest import PatientRecord, save_manifest
from oncoscope.data_acquisition.splits import manifest_hash, stratified_patient_split, verify_no_overlap
from oncoscope.validation.checks import CheckResult, duplicate_content_detection, duplicate_patient_ids, sha256_file
from oncoscope.validation.report import save_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "msd_task01" / "Task01_BrainTumour"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
ARCHIVE_SHA256 = "D423911308D2AE5396D9C6BF4FAD2B68CFDE2DD09044269DA9C0D639C22753C4"
MODALITY_ORDER = ["FLAIR", "T1w", "t1gd", "T2w"]  # verified from dataset.json "modality"
ALLOWED_LABELS = {0, 1, 2, 3}  # verified from dataset.json "labels"
TUMOR_LABELS = {1, 2, 3}
VOXEL_VOLUME_MM3 = 1.0  # verified 1x1x1mm isotropic spacing


def discover_patients() -> list[dict]:
    images_dir = DATASET_DIR / "imagesTr"
    labels_dir = DATASET_DIR / "labelsTr"
    entries = []
    for image_path in sorted(images_dir.glob("BRATS_*.nii.gz")):
        patient_id = image_path.stem.replace(".nii", "")
        label_path = labels_dir / image_path.name
        entries.append({"patient_id": patient_id, "image": image_path, "label": label_path if label_path.exists() else None})
    return entries


def process_patient(entry: dict) -> tuple[PatientRecord | None, list[CheckResult], dict | None]:
    pid, image_path, label_path = entry["patient_id"], entry["image"], entry["label"]
    results: list[CheckResult] = []

    if label_path is None:
        return None, [CheckResult("missing_label_file", pid, False, f"no labelsTr file for {pid}")], None

    img = nib.load(str(image_path))
    lbl = nib.load(str(label_path))
    image_data = img.get_fdata(dtype=np.float32)  # load each file exactly once
    label_data = lbl.get_fdata(dtype=np.float32)

    shape_ok = img.shape[:3] == lbl.shape[:3]
    affine_ok = bool(np.allclose(img.affine, lbl.affine, atol=1e-3))
    results.append(CheckResult("image_mask_alignment", pid, shape_ok and affine_ok,
                                f"shape_ok={shape_ok} affine_ok={affine_ok} img_shape={img.shape} label_shape={lbl.shape}"))

    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    spacing_ok = all(0.1 <= s <= 10.0 for s in spacing)
    results.append(CheckResult("spacing_in_range", pid, spacing_ok, f"spacing={spacing}"))

    n_channels_ok = img.ndim == 4 and img.shape[-1] == len(MODALITY_ORDER)
    results.append(CheckResult("modality_channel_count", pid, n_channels_ok, f"shape={img.shape}"))

    present_labels = {int(v) for v in np.unique(label_data)}
    invalid_labels = present_labels - ALLOWED_LABELS
    results.append(CheckResult("label_integrity", pid, not invalid_labels,
                                f"present={sorted(present_labels)} invalid={sorted(invalid_labels)}"))

    image_nonfinite = int((~np.isfinite(image_data)).sum())
    results.append(CheckResult("nonfinite_values", f"{pid}_image", image_nonfinite == 0, f"count={image_nonfinite}"))
    label_nonfinite = int((~np.isfinite(label_data)).sum())
    results.append(CheckResult("nonfinite_values", f"{pid}_label", label_nonfinite == 0, f"count={label_nonfinite}"))

    sha_image = sha256_file(image_path)
    sha_label = sha256_file(label_path)

    # store paths relative to the repo root -- a collaborator's checkout will
    # have this data at the same relative location but a different absolute
    # drive/directory, and the manifest must resolve there too.
    rel_image_path = image_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    rel_label_path = label_path.resolve().relative_to(PROJECT_ROOT).as_posix()

    record = PatientRecord(
        patient_id=pid,
        source="MSD-Task01_BrainTumour-release2.0",
        split="unassigned",
        modality_paths={name: rel_image_path for name in MODALITY_ORDER},
        mask_path=rel_label_path,
        sha256={"image": sha_image, "label": sha_label},
        affine=img.affine.tolist(),
        spacing=spacing,
        provenance=f"s3://msd-for-monai/Task01_BrainTumour.tar, CC-BY-SA 4.0, downloaded 2026-11-27, archive_sha256={ARCHIVE_SHA256}",
    )

    tumor_voxels = int(np.isin(label_data, list(TUMOR_LABELS)).sum())
    stats = {
        "tumor_voxel_count": tumor_voxels,
        "tumor_volume_mm3": tumor_voxels * VOXEL_VOLUME_MM3,
        "label_counts": {int(v): int((label_data == v).sum()) for v in ALLOWED_LABELS},
    }

    return record, results, stats


def stratum_for_patient(volume_mm3: float, tertile_bounds: tuple[float, float]) -> str:
    low, high = tertile_bounds
    if volume_mm3 <= low:
        return "low"
    if volume_mm3 <= high:
        return "medium"
    return "high"


def main() -> None:
    start = time.time()
    entries = discover_patients()
    print(f"discovered {len(entries)} patient entries in imagesTr/labelsTr")

    records: list[PatientRecord] = []
    all_results: list[CheckResult] = []
    tumor_stats: dict[str, dict] = {}
    patient_ids: list[str] = []

    for i, entry in enumerate(entries):
        patient_ids.append(entry["patient_id"])
        record, results, stats = process_patient(entry)
        all_results.extend(results)
        if record is not None:
            records.append(record)
            tumor_stats[record.patient_id] = stats
        if (i + 1) % 50 == 0 or (i + 1) == len(entries):
            print(f"  processed {i + 1}/{len(entries)} ({time.time() - start:.1f}s elapsed)")

    all_results.append(duplicate_patient_ids(patient_ids))
    hashes_by_patient = {r.patient_id: r.sha256["image"] for r in records}
    all_results.append(duplicate_content_detection(hashes_by_patient))

    report = save_report(all_results, MANIFEST_DIR / "m1_integrity_report.json")
    print(f"integrity report: {report['total_checks']} checks, {report['total_failed']} failed")
    if report["failures"]:
        print("FAILURES (investigate individually, never silently excluded):")
        for f in report["failures"]:
            print(" ", f)

    (MANIFEST_DIR / "m1_tumor_stats.json").write_text(json.dumps(tumor_stats, indent=2))

    volumes = sorted(s["tumor_volume_mm3"] for s in tumor_stats.values())
    n = len(volumes)
    tertile_bounds = (volumes[n // 3], volumes[2 * n // 3])
    patient_strata = {pid: stratum_for_patient(tumor_stats[pid]["tumor_volume_mm3"], tertile_bounds) for pid in tumor_stats}

    split = stratified_patient_split(patient_strata, seed=42)
    verify_no_overlap(split)
    split_hash = manifest_hash(split)
    print(f"split sizes: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}, hash={split_hash}")

    for r in records:
        r.split = next(s for s in ["train", "val", "test"] if r.patient_id in split[s])

    save_manifest(records, MANIFEST_DIR / "msd_task01_patient_manifest.json")
    (MANIFEST_DIR / "msd_task01_splits.json").write_text(
        json.dumps({"split": split, "hash": split_hash, "strata_tertile_bounds_mm3": list(tertile_bounds)}, indent=2)
    )

    dup_content = next(r for r in all_results if r.check == "duplicate_content")
    dup_patients = next(r for r in all_results if r.check == "duplicate_patient_ids")

    dataset_summary = {
        "source": "MSD-Task01_BrainTumour-release2.0",
        "licence": "CC-BY-SA 4.0",
        "archive_sha256": ARCHIVE_SHA256,
        "patient_count": len(records),
        "modality_order": MODALITY_ORDER,
        "labels": {"0": "background", "1": "edema", "2": "non-enhancing tumor", "3": "enhancing tumour"},
        "split_counts": {k: len(v) for k, v in split.items()},
        "split_hash": split_hash,
        "integrity_checks_total": report["total_checks"],
        "integrity_failures": report["total_failed"],
        "duplicate_patient_ids_found": not dup_patients.passed,
        "duplicate_content_found": not dup_content.passed,
    }
    (MANIFEST_DIR / "msd_task01_summary.json").write_text(json.dumps(dataset_summary, indent=2))
    print(f"done in {time.time() - start:.1f}s total.")
    print(json.dumps(dataset_summary, indent=2))


if __name__ == "__main__":
    main()
