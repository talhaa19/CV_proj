"""Real dataset validation + manifest + frozen split for Pretreat-MetsToBrain-Masks.
Directive section 4/6. Reuses oncoscope.validation.checks and
oncoscope.data_acquisition.{manifest,splits} -- the same generic,
dataset-agnostic functions the MSD validation pipeline used -- rather than
re-implementing validation logic.

Label taxonomy note (verified directly, not assumed from the paper's prose
or naming convention): real segmentation files carry labels {0,1,2,3}, NOT
BraTS2018's {0,1,2,4}. Confirmed across a 15-patient sample before this
script existed; this script verifies it across all 200. The paper's own
text ("label taxonomy follows BraTS 2018") does not literally match the
real downloaded data's numbering -- documented, not silently "corrected"
to match the paper's claim.

Modality file-name convention (BraTS-MET native naming, confirmed from the
actual files): t1n=T1 (native/pre-contrast), t1c=T1Gd (post-contrast),
t2w=T2, t2f=T2-FLAIR, seg=segmentation mask.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.data_acquisition.manifest import PatientRecord, save_manifest, manifest_sha256
from oncoscope.data_acquisition.splits import stratified_patient_split, verify_no_overlap, manifest_hash
from oncoscope.validation.checks import (
    CheckResult,
    cross_modality_affine_consistency,
    duplicate_content_detection,
    duplicate_patient_ids,
    image_mask_alignment,
    label_integrity,
    missing_modality_flags,
    nonfinite_check,
    sha256_file,
    spacing_dimension_check,
    tumor_volume_stats,
)

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
OUT_DIR = ROOT / "data" / "manifests"
ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
MODALITY_SUFFIXES = {"T1": "t1n", "T1Gd": "t1c", "T2": "t2w", "FLAIR": "t2f"}
ALLOWED_LABELS = {0, 1, 2, 3}
VOXEL_VOLUME_MM3 = 1.0  # confirmed 1mm isotropic spacing directly from headers


def patient_modality_paths(patient_dir: Path) -> dict[str, Path]:
    pid = patient_dir.name
    return {name: patient_dir / f"{pid}-{suffix}.nii.gz" for name, suffix in MODALITY_SUFFIXES.items()}


def main() -> None:
    t0 = time.time()
    patient_dirs = sorted(p for p in DATASET_ROOT.iterdir() if p.is_dir())
    patient_ids = [p.name for p in patient_dirs]
    print(f"Found {len(patient_dirs)} patient directories.")

    all_checks: list[CheckResult] = [duplicate_patient_ids(patient_ids)]
    records: list[PatientRecord] = []
    tumor_stats: list[dict] = []
    content_hashes: dict[str, str] = {}
    failures: list[str] = []

    for i, patient_dir in enumerate(patient_dirs):
        pid = patient_dir.name
        modality_paths = patient_modality_paths(patient_dir)
        mask_path = patient_dir / f"{pid}-seg.nii.gz"

        missing = [name for name, p in modality_paths.items() if not p.exists()]
        all_checks.append(missing_modality_flags(pid, {k: (v if v.exists() else None) for k, v in modality_paths.items()}))
        if missing or not mask_path.exists():
            failures.append(f"{pid}: missing files {missing + (['seg'] if not mask_path.exists() else [])}")
            continue

        affine_check = cross_modality_affine_consistency(pid, modality_paths)
        align_check = image_mask_alignment(pid, modality_paths["T1"], mask_path)
        spacing_check = spacing_dimension_check(pid, mask_path, expected_spacing_range=(0.5, 2.0))
        label_check = label_integrity(pid, mask_path, ALLOWED_LABELS)
        nonfinite_checks = [nonfinite_check(pid, p) for p in list(modality_paths.values()) + [mask_path]]
        all_checks.extend([affine_check, align_check, spacing_check, label_check, *nonfinite_checks])

        stats = tumor_volume_stats(pid, mask_path, {1, 2, 3}, VOXEL_VOLUME_MM3)
        tumor_stats.append(stats)

        file_hashes = {name: sha256_file(p) for name, p in modality_paths.items()}
        file_hashes["seg"] = sha256_file(mask_path)
        content_hashes[pid] = file_hashes["seg"]  # mask content as the duplicate-detection key (cheapest meaningful proxy)

        import nibabel as nib
        img = nib.load(str(mask_path))
        records.append(PatientRecord(
            patient_id=pid, source="Pretreat-MetsToBrain-Masks-v1", split="unassigned",
            modality_paths={k: str(v.relative_to(ROOT)) for k, v in modality_paths.items()},
            mask_path=str(mask_path.relative_to(ROOT)),
            sha256=file_hashes, affine=img.affine.tolist(), spacing=tuple(float(s) for s in img.header.get_zooms()[:3]),
            provenance="TCIA, DOI 10.7937/6be1-r748, CC BY 4.0, downloaded via IBM Aspera Connect 2026-12-05",
        ))

        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{len(patient_dirs)} patients processed ({time.time() - t0:.0f}s elapsed)")

    all_checks.append(duplicate_content_detection(content_hashes))

    failed_checks = [c for c in all_checks if not c.passed]
    print(f"\n{len(all_checks)} checks run, {len(failed_checks)} failed.")
    for c in failed_checks:
        print(f"  FAILED: {c.check} ({c.patient_id}) -- {c.detail}")
    if failures:
        print(f"\n{len(failures)} patients had missing files:")
        for f in failures:
            print(f"  {f}")

    # Split: no official patient-level split is published by TCIA or referenced in the paper's read
    # sections -- generating a deterministic, disclosed, stratified 80/20 split (160/40), reusing the
    # same stratified_patient_split the MSD track used, stratifying by tumor-volume tertile.
    eligible_ids = [r.patient_id for r in records]
    volumes = {s["patient_id"]: s["tumor_volume_mm3"] for s in tumor_stats}
    sorted_by_volume = sorted(eligible_ids, key=lambda pid: volumes[pid])
    n = len(sorted_by_volume)
    tertile_bounds = (n // 3, 2 * n // 3)
    strata = {}
    for idx, pid in enumerate(sorted_by_volume):
        strata[pid] = "low" if idx < tertile_bounds[0] else ("mid" if idx < tertile_bounds[1] else "high")

    split = stratified_patient_split(strata, train_frac=0.8, val_frac=0.0, test_frac=0.2, seed=42)
    # 80% "train" bucket further divided: reserve a validation subset from it (directive section 6: never
    # tune/select on the 40 held-out test patients; dev cohort needs its own val slice).
    dev_ids = split["train"]
    dev_strata = {pid: strata[pid] for pid in dev_ids}
    dev_split = stratified_patient_split(dev_strata, train_frac=0.85, val_frac=0.15, test_frac=0.0, seed=43)
    final_split = {"train": dev_split["train"], "val": dev_split["val"], "test": split["test"]}
    verify_no_overlap(final_split)

    for r in records:
        if r.patient_id in final_split["train"]:
            r.split = "train"
        elif r.patient_id in final_split["val"]:
            r.split = "val"
        elif r.patient_id in final_split["test"]:
            r.split = "test"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "pretreat_metstobrain_masks_manifest.json"
    save_manifest(records, manifest_path)

    split_path = OUT_DIR / "pretreat_metstobrain_masks_splits.json"
    split_record = {
        "split": final_split,
        "hash": manifest_hash(final_split),
        "method": "deterministic stratified (tumor-volume tertile), seed=42 (test split) + seed=43 (train/val within dev cohort) -- "
                  "no official split published by TCIA or found in the read sections of the paper; disclosed as this project's own split, per directive section 6",
        "counts": {k: len(v) for k, v in final_split.items()},
    }
    split_path.write_text(json.dumps(split_record, indent=2))

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_patients_found": len(patient_dirs),
        "n_patients_valid": len(records),
        "n_patients_failed": len(failures),
        "n_checks_run": len(all_checks),
        "n_checks_failed": len(failed_checks),
        "label_taxonomy_observed": sorted(ALLOWED_LABELS),
        "split_counts": split_record["counts"],
        "split_hash": split_record["hash"],
        "manifest_sha256": manifest_sha256(manifest_path),
        "elapsed_seconds": time.time() - t0,
    }
    (ARTIFACT_DIR / "dataset_validation_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nWrote {manifest_path}")
    print(f"Wrote {split_path}")
    print(f"Split counts: {split_record['counts']}")
    print(f"Summary: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
