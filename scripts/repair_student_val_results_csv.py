"""One-off repair for the CSV-integrity bug (2026-12-05, "URGENT -- FINAL
EVALUATION CSV INTEGRITY CORRECTION"): artifacts/adamm_cpu/student_val_results.csv
was written with no header row by a process that loaded the pre-fix code
(see scripts/run_adamm_evaluation.py's _ensure_csv_header_is_safe_to_append_to).
This is a RECOVERY script, not part of the regular pipeline -- run once,
by hand, after the live writer process has fully exited.

What it does, in order (never deletes data, always backs up the original
first):
1. Backs up the raw file (no header, 133 data rows as found) to
   student_val_results.csv.pre_repair_backup -- so the original bytes are
   never lost even if this script has a bug.
2. Parses every row using the exact 49-field schema this project's
   evaluate_checkpoint/evaluate_teacher_checkpoint writers use
   (csv.DictWriter(fieldnames=sorted(row.keys()))) -- confirmed by direct
   inspection that every one of the 133 rows has exactly 49 comma-separated
   fields, so this mapping is unambiguous.
3. Splits rows by checkpoint_sha256: the DEPLOYED checkpoint's hash (the
   one actually exported to data/checkpoints/adamm_deployment/student.pt --
   student_corrected_best.pt, "best" vs "last" selection, see
   artifacts/adamm_cpu/final_delivery_run.log's own "SELECTED: student_best"
   line) vs the REJECTED "last" candidate's hash. The rejected candidate's
   6 rows (complete-modality-only, from STEP 4/5's selection pass) are
   genuine data -- moved to their own file, never discarded, but kept OUT
   of the canonical student_val_results.csv, which should only describe the
   checkpoint that was actually deployed.
4. For the deployed checkpoint's rows: verifies that deduplicating by
   (patient, condition) yields exactly 120 rows (8 validation patients x
   15 modality combinations), and that every duplicate pair found has
   IDENTICAL metric values before collapsing it to one row (proving the
   duplication was caused by the broken-resumability bug re-running
   already-done cases, not by two genuinely different evaluations being
   silently merged) -- raises loudly instead of silently picking a
   value if any duplicate pair disagrees.
5. Writes the deduplicated 120-row result back to student_val_results.csv
   WITH a real header this time, and the rejected candidate's 6 rows to
   student_selection_last_candidate_results.csv, also with a header.
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
OUT_CSV = ARTIFACT_DIR / "student_val_results.csv"
BACKUP_CSV = ARTIFACT_DIR / "student_val_results.csv.pre_repair_backup"
REJECTED_CANDIDATE_CSV = ARTIFACT_DIR / "student_selection_last_candidate_results.csv"

FIELDNAMES = sorted([
    "ED_dice", "ED_fn_volume_mm3", "ED_fp_volume_mm3", "ED_hd95_mm", "ED_iou", "ED_precision", "ED_recall",
    "ET_dice", "ET_fn_volume_mm3", "ET_fp_volume_mm3", "ET_hd95_mm", "ET_iou", "ET_precision", "ET_recall",
    "NET_dice", "NET_fn_volume_mm3", "NET_fp_volume_mm3", "NET_hd95_mm", "NET_iou", "NET_precision", "NET_recall",
    "checkpoint_sha256", "condition", "inference_config_key", "latency_s",
    "lesion_ED_lesion_fn", "lesion_ED_lesion_fp", "lesion_ED_lesion_precision", "lesion_ED_lesion_recall",
    "lesion_ED_lesion_tp", "lesion_ED_n_gt_lesions", "lesion_ED_n_pred_lesions",
    "lesion_ET_lesion_fn", "lesion_ET_lesion_fp", "lesion_ET_lesion_precision", "lesion_ET_lesion_recall",
    "lesion_ET_lesion_tp", "lesion_ET_n_gt_lesions", "lesion_ET_n_pred_lesions",
    "lesion_NET_lesion_fn", "lesion_NET_lesion_fp", "lesion_NET_lesion_precision", "lesion_NET_lesion_recall",
    "lesion_NET_lesion_tp", "lesion_NET_n_gt_lesions", "lesion_NET_n_pred_lesions",
    "n_present_modalities", "patient", "voxel_volume_mm3",
])


def main() -> None:
    if not BACKUP_CSV.exists():
        shutil.copy2(OUT_CSV, BACKUP_CSV)
        print(f"backed up original (headerless) file to {BACKUP_CSV}")
    else:
        print(f"backup already exists at {BACKUP_CSV} -- not overwriting it")

    raw_rows = []
    with open(BACKUP_CSV, newline="") as f:
        for line_num, raw in enumerate(csv.reader(f), start=1):
            if len(raw) != len(FIELDNAMES):
                raise RuntimeError(f"line {line_num} has {len(raw)} fields, expected {len(FIELDNAMES)} -- refusing to guess a mapping")
            raw_rows.append(dict(zip(FIELDNAMES, raw)))
    print(f"parsed {len(raw_rows)} raw data rows (no header in the original file)")

    # Real gap found while running this script: torch.save()'s zip-based serialization is not
    # byte-for-byte deterministic across separate calls even for identical tensors (internal
    # timestamps/metadata differ), so re-exporting the SAME raw training checkpoint via
    # export_student_deployment_state_dicts a second time (as the real deployment pipeline's own
    # step6_7_export_and_register does, to a different output path) does NOT reproduce the exact
    # sha256 this evaluation run recorded for it. The checkpoint_sha256 column is still internally
    # consistent WITHIN this one evaluation run (same export, reused via AdaMMCheckpointRegistry's
    # cache for every row), so identifying "the selected checkpoint's hash" by WHICH hash has the
    # much larger row count (the full 120-case evaluation only ever ran for the selected
    # checkpoint; the rejected "last" candidate only ever got the 6-row selection-phase pass) is
    # the correct, robust signal here -- not byte-identity with any later re-export.
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in raw_rows:
        by_hash[r["checkpoint_sha256"]].append(r)
    if len(by_hash) != 2:
        raise RuntimeError(f"expected exactly 2 distinct checkpoint hashes (selected 'best' + rejected 'last' candidates), found {len(by_hash)}: {sorted(by_hash)} -- refusing to guess which is which")
    counts = {h: len(rs) for h, rs in by_hash.items()}
    deployed_hash, rejected_hash = sorted(counts, key=lambda h: -counts[h])
    if counts[rejected_hash] != 6:
        raise RuntimeError(f"expected the rejected candidate's hash to have exactly 6 selection-phase rows, found {counts[rejected_hash]} for {rejected_hash}")
    print(f"selected (deployed) checkpoint hash: {deployed_hash} ({counts[deployed_hash]} rows); "
          f"rejected candidate hash: {rejected_hash} ({counts[rejected_hash]} rows)")

    deployed_rows = by_hash[deployed_hash]
    rejected_rows = by_hash[rejected_hash]

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in deployed_rows:
        groups[(r["patient"], r["condition"])].append(r)

    deduped = []
    for key, group in groups.items():
        if len(group) > 1:
            # latency_s is real wall-clock timing, not a segmentation metric -- it genuinely varies
            # run to run (CPU scheduling noise) even for an identical deterministic forward pass,
            # so it is excluded from the "must be identical" check below.
            numeric_cols = [k for k in FIELDNAMES if k not in ("patient", "condition", "checkpoint_sha256", "inference_config_key", "latency_s")]
            first = group[0]
            for other in group[1:]:
                for col in numeric_cols:
                    a, b = first[col], other[col]
                    same = a == b or (a == "nan" and b == "nan") or (a == "inf" and b == "inf")
                    if not same:
                        raise RuntimeError(
                            f"duplicate rows for {key} disagree on {col!r}: {a!r} vs {b!r} -- "
                            "refusing to silently pick one; this would mean two genuinely different "
                            "evaluation runs got merged, not just the resumability bug re-running the same case."
                        )
        deduped.append(group[-1])  # all duplicates verified identical above -- keep the last (full-evaluation-phase) copy

    print(f"deduplicated to {len(deduped)} unique (patient, condition) rows for the deployed checkpoint")
    patients = sorted({r["patient"] for r in deduped})
    conditions = sorted({r["condition"] for r in deduped})
    print(f"  {len(patients)} unique patients, {len(conditions)} unique conditions")
    if len(deduped) != len(patients) * len(conditions):
        raise RuntimeError(f"expected a full {len(patients)}x{len(conditions)} grid ({len(patients)*len(conditions)} rows), got {len(deduped)} -- some (patient, condition) pairs are missing")
    if len(patients) != 8 or len(conditions) != 15:
        raise RuntimeError(f"expected exactly 8 validation patients x 15 modality combinations, got {len(patients)} patients x {len(conditions)} conditions")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in sorted(deduped, key=lambda r: (r["patient"], r["condition"])):
            writer.writerow(row)
    print(f"wrote {len(deduped)} rows (with header) to {OUT_CSV}")

    if rejected_rows:
        with open(REJECTED_CANDIDATE_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for row in rejected_rows:
                writer.writerow(row)
        print(f"wrote {len(rejected_rows)} rejected-candidate selection rows (with header) to {REJECTED_CANDIDATE_CSV}")


if __name__ == "__main__":
    main()
