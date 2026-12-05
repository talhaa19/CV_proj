"""Real evaluation of trained AdaMM checkpoints on the frozen validation
cohort (directive section 12, "PREPARE FINAL DELIVERY WHILE TRAINING
CONTINUES"). Reuses oncoscope.evaluation.metrics (already dataset-agnostic)
for every metric computation, and -- as of this rewrite -- reuses the real
deployment inference path (oncoscope.inference.adamm_predict.run_adamm_inference,
the exact code the backend API calls) rather than a separate hand-rolled
forward pass, so evaluation numbers are honest about what the deployed
model actually does: real full-volume sliding-window inference at the
patient's native geometry (no center-crop shortcut), not a 64^3 crop of
each volume.

Never touches the held-out test split (directive's own rule, and
CLAUDE.md's non-negotiable constraint) -- this script only reads
split['val'].

Audit note (see docs/handoff/ADAMM_TRAINING_AUDIT.md section 4): the
currently-running training process only ever trains on ONE of the 15
modality combinations (missing-T1 only), so 14 of the 15 Adapter Bank
entries this script evaluates will be running on randomly-initialized
weights. This script still evaluates all 15 -- that is itself the
evidence needed to honestly report which combinations are and are not
usable from this training run, not something to skip because the answer
for 14/15 is expected to be poor.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.evaluation.metrics import aggregate_metric_rows, per_region_lesion_metrics, per_region_voxel_metrics
from oncoscope.evaluation.tumor_analytics import spacing_from_affine
from oncoscope.inference.adamm_predict import run_adamm_inference, run_adamm_teacher_inference
from oncoscope.models.adamm.backbone import N_COMBINATIONS, N_MODALITIES
from oncoscope.models.adamm.deployment import export_student_deployment_state_dicts, export_teacher_deployment_state_dict
from oncoscope.models.adamm.lgrm import N_LESION_TYPES
from oncoscope.models.adamm.model import AdaMMConfig
from oncoscope.preprocessing.adamm_transforms import PRETREAT_MODALITY_ORDER, convert_pretreat_label_to_onehot, patient_files

DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"
ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
REGIONS = ("NET", "ED", "ET")  # matches oncoscope.models.adamm.lgrm.LESION_TYPES order


def all_15_combinations() -> list[list[bool]]:
    """Every non-empty 4-bit presence pattern, ordered by combination_id
    1..15 -- matches oncoscope.models.adamm.backbone.modality_mask_to_combination_id's
    own bit layout, so condition labels line up with what the Adapter Bank
    actually selects."""
    combos = [[bool(bits & (1 << i)) for i in range(N_MODALITIES)] for bits in range(1, 2 ** N_MODALITIES)]
    assert len(combos) == N_COMBINATIONS
    return combos


def condition_label(present_flags: list[bool]) -> str:
    missing = [m for m, p in zip(PRETREAT_MODALITY_ORDER, present_flags) if not p]
    return "complete" if not missing else "missing_" + "_".join(missing)


def checkpoint_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ground_truth(label_path: Path) -> np.ndarray:
    """Raw NIfTI load, no resampling -- must stay in the SAME native
    geometry as run_adamm_inference's output (which also never resamples),
    since the dataset's own image-mask alignment was already verified
    (scripts/run_adamm_dataset_validation.py, 2002/2002 checks passed)."""
    arr = np.asarray(nib.load(str(label_path)).dataobj, dtype=np.float32)
    return convert_pretreat_label_to_onehot(arr)


_NUMERIC_ROW_KEYS_EXCLUDED = ("patient", "condition", "checkpoint_sha256", "inference_config_key")


def inference_config_key(model_config: AdaMMConfig, roi_size: tuple[int, int, int], lesion_checkpoint_path: Path | None) -> str:
    """Backend-correction directive (2026-12-05, item 7): the resumable cache
    was previously keyed ONLY on checkpoint_sha256 -- re-running this script
    against the SAME checkpoint but a different roi_size, base_channels, or
    lesion-gating on/off would silently reuse rows computed under the old
    configuration instead of re-evaluating, since `_load_existing_rows` had
    no way to tell the two apart. The exact patient/condition pair is
    already part of the cache key (see `already_done` below); this adds the
    inference configuration itself as the other real axis the directive
    calls out, so a config change always invalidates stale rows rather than
    silently mixing them with the corrected experiment's real results."""
    gating = "on" if lesion_checkpoint_path is not None else "off"
    return f"roi{roi_size[0]}x{roi_size[1]}x{roi_size[2]}_basechannels{model_config.base_channels}_gating{gating}"


def _load_existing_rows(out_csv: Path, checkpoint_sha256_value: str, config_key: str) -> list[dict]:
    """Real gap found and fixed (2026-12-05, independent audit, item 10):
    evaluation used to always open `out_csv` in "w" mode, so interrupting
    and re-running a long evaluation silently discarded every already-
    completed (patient, condition) case for that checkpoint. Keyed by
    checkpoint SHA-256 AND the inference configuration (item 7 -- see
    inference_config_key's docstring) so resuming never confuses results
    from a different checkpoint OR a different inference configuration that
    happened to reuse the same CSV path. Returns the already-completed rows
    (numeric fields coerced back to float) for this exact checkpoint and
    configuration, so the final aggregation covers them too, not just
    whatever runs in this invocation."""
    if not out_csv.exists():
        return []
    rows = []
    with open(out_csv, newline="") as f:
        for raw in csv.DictReader(f):
            if raw.get("checkpoint_sha256") != checkpoint_sha256_value:
                continue
            # Rows written before this cache-keying fix have no inference_config_key column at
            # all -- treat a missing/blank value as NOT a match (forces re-evaluation) rather than
            # as a wildcard, since "unknown configuration" must never be assumed compatible.
            if raw.get("inference_config_key") != config_key:
                continue
            row = {}
            for k, v in raw.items():
                if k in _NUMERIC_ROW_KEYS_EXCLUDED:
                    row[k] = v
                else:
                    try:
                        row[k] = float(v)
                    except (TypeError, ValueError):
                        row[k] = v
            rows.append(row)
    return rows


def _expected_header_line(fieldnames: list[str]) -> str:
    """The exact text csv.DictWriter.writeheader() would write for these
    fieldnames (same dialect/quoting), as a single comparable line."""
    import io

    buf = io.StringIO()
    csv.writer(buf).writerow(fieldnames)
    return buf.getvalue().strip()


def _ensure_csv_header_is_safe_to_append_to(out_csv: Path, fieldnames: list[str]) -> None:
    """Real gap found and fixed (2026-12-05, independent audit, "URGENT --
    FINAL EVALUATION CSV INTEGRITY CORRECTION"): `evaluate_checkpoint` used
    to decide "a" vs "w" purely from `out_csv.exists()`, with no check that
    an EXISTING file actually had a header at all, let alone one matching
    this schema. A pre-existing file with no header (or an incompatible
    one) silently kept being appended to under that same wrong/missing
    header -- and because `_load_existing_rows` reads this same file with
    `csv.DictReader`, which treats line 1 as the column names, a headerless
    file makes EVERY subsequent read misparse row 1 as the header, so
    `already_done` is always empty and resumability silently never works
    (every invocation recomputes and appends everything again, compounding
    the corruption with duplicate rows).

    This refuses to proceed rather than silently keep appending under a
    wrong/missing header: a file that doesn't exist or is empty is fine
    (the caller writes a fresh header); a file whose first line already
    matches `fieldnames` exactly is fine (safe to append to); anything else
    -- no header, or a different/incompatible schema -- raises loudly so a
    human decides how to repair the existing data, instead of this writer
    making the problem worse on its own."""
    if not out_csv.exists() or out_csv.stat().st_size == 0:
        return
    expected = _expected_header_line(fieldnames)
    with open(out_csv, newline="") as f:
        actual_first_line = f.readline().rstrip("\r\n")
    if actual_first_line != expected:
        raise RuntimeError(
            f"{out_csv} already has content but its first line is not a matching CSV header for "
            f"this schema -- refusing to append under a missing/incompatible header. "
            f"Expected: {expected!r}; found: {actual_first_line!r}. Repair or move the existing "
            f"file aside first (see docs/handoff/ADAMM_TRAINING_AUDIT.md's CSV-integrity addendum)."
        )


def _build_metrics_row(result, gt: np.ndarray, base_fields: dict) -> dict:
    """Shared metrics-row construction for both the student (evaluate_checkpoint)
    and teacher (evaluate_teacher_checkpoint) paths -- same regions, same
    per-voxel and per-lesion metrics, same real per-axis spacing for HD95,
    so the two are computed identically and are directly comparable."""
    spacing = spacing_from_affine(result.affine)
    voxel_volume_mm3 = float(spacing[0] * spacing[1] * spacing[2])
    row = dict(base_fields)
    row["latency_s"] = round(result.latency_seconds, 3)
    row["voxel_volume_mm3"] = round(voxel_volume_mm3, 4)
    row.update(per_region_voxel_metrics(result.binary_masks, gt, voxel_volume_mm3, regions=REGIONS, spacing=spacing))
    lesion_metrics = per_region_lesion_metrics(result.binary_masks, gt, voxel_volume_mm3, regions=REGIONS)
    row.update({f"lesion_{k}": v for k, v in lesion_metrics.items()})
    return row


def evaluate_teacher_checkpoint(checkpoint_path: Path, val_ids: list[str], model_config: AdaMMConfig, out_csv: Path, roi_size: tuple[int, int, int] = (64, 64, 64)) -> list[dict]:
    """Teacher-branch counterpart to evaluate_checkpoint, added 2026-12-05
    for the required teacher-vs-student comparison. The teacher
    (run_adamm_teacher_inference) only ever runs on the complete-modality
    condition (it was never trained on a missing-modality input -- see that
    function's own docstring), so there is no 15-combination loop here, and
    results are written to their OWN CSV (teacher_val_results.csv), never
    mixed into student_val_results.csv -- the two measure different models
    and must stay in separate, unambiguous records (user requirement:
    "exclude unrelated cached records"). Called with the SAME val_ids the
    student's full evaluation used (same split, same --max-val-patients
    bound), so the resulting per-patient rows are directly comparable,
    case for case, on identical validation cases -- not just an aggregate
    comparison that could hide per-patient disagreement."""
    checkpoint_sha256_value = checkpoint_sha256(checkpoint_path)
    config_key = f"teacher_roi{roi_size[0]}x{roi_size[1]}x{roi_size[2]}_basechannels{model_config.base_channels}"
    rows: list[dict] = _load_existing_rows(out_csv, checkpoint_sha256_value, config_key)
    already_done = {r["patient"] for r in rows}
    if already_done:
        print(f"Resuming {out_csv}: {len(already_done)} patients already completed for this teacher checkpoint and config ({config_key}), skipping them.")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if out_csv.exists() and out_csv.stat().st_size > 0 else "w"
    header_checked = False
    with open(out_csv, file_mode, newline="") as f:
        writer = None
        for pid in val_ids:
            if pid in already_done:
                continue
            files = patient_files(DATASET_ROOT / pid, pid)
            gt = load_ground_truth(Path(files["label"]))
            modality_paths = {m: Path(files[m]) for m in PRETREAT_MODALITY_ORDER}  # always complete -- see docstring
            result = run_adamm_teacher_inference(checkpoint_path=checkpoint_path, modality_paths=modality_paths, model_config=model_config, roi_size=roi_size)
            row = _build_metrics_row(result, gt, {
                "patient": pid, "condition": "complete", "checkpoint_sha256": checkpoint_sha256_value,
                "inference_config_key": config_key, "n_present_modalities": N_MODALITIES,
            })
            rows.append(row)
            if writer is None:
                fieldnames = sorted(row.keys())
                if not header_checked:
                    if file_mode == "a":
                        _ensure_csv_header_is_safe_to_append_to(out_csv, fieldnames)
                    header_checked = True
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if file_mode == "w":
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
    return rows


def evaluate_checkpoint(
    checkpoint_path: Path, lesion_checkpoint_path: Path | None,
    val_ids: list[str], model_config: AdaMMConfig, combinations: list[list[bool]],
    out_csv: Path, roi_size: tuple[int, int, int] = (64, 64, 64),
) -> list[dict]:
    checkpoint_sha256_value = checkpoint_sha256(checkpoint_path)
    config_key = inference_config_key(model_config, roi_size, lesion_checkpoint_path)
    rows: list[dict] = _load_existing_rows(out_csv, checkpoint_sha256_value, config_key)
    already_done = {(r["patient"], r["condition"]) for r in rows}
    if already_done:
        print(f"Resuming {out_csv}: {len(already_done)} (patient, condition) cases already completed for this checkpoint and inference config ({config_key}), skipping them.")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if out_csv.exists() and out_csv.stat().st_size > 0 else "w"
    header_checked = False
    with open(out_csv, file_mode, newline="") as f:
        writer = None
        for pid in val_ids:
            files = patient_files(DATASET_ROOT / pid, pid)
            gt = load_ground_truth(Path(files["label"]))
            for present_flags in combinations:
                condition = condition_label(present_flags)
                if (pid, condition) in already_done:
                    continue
                modality_paths = {m: Path(files[m]) for m, p in zip(PRETREAT_MODALITY_ORDER, present_flags) if p}
                result = run_adamm_inference(
                    checkpoint_path=checkpoint_path, modality_paths=modality_paths,
                    lesion_checkpoint_path=lesion_checkpoint_path, model_config=model_config, roi_size=roi_size,
                )
                row = _build_metrics_row(result, gt, {
                    "patient": pid, "condition": condition, "checkpoint_sha256": checkpoint_sha256_value,
                    "inference_config_key": config_key, "n_present_modalities": sum(present_flags),
                })
                rows.append(row)
                if writer is None:
                    fieldnames = sorted(row.keys())
                    if not header_checked:
                        if file_mode == "a":
                            _ensure_csv_header_is_safe_to_append_to(out_csv, fieldnames)
                        header_checked = True
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    if file_mode == "w":
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
    return rows


def write_markdown_table(summary: dict, out_md: Path) -> None:
    lines = ["# AdaMM Evaluation Summary", ""]
    lines.append(f"Checkpoint SHA-256: `{summary['checkpoint_sha256']}`")
    lines.append(f"Validation patients: {summary['n_val_patients']} (never the held-out test set)")
    lines.append("")
    lines.append("| Condition | n present modalities | NET Dice | ED Dice | ET Dice | mean latency (s) |")
    lines.append("|---|---|---|---|---|---|")
    for cond, agg in summary["student_by_condition"].items():
        n_present = agg.get("n_present_modalities_mean", "?")
        net_dice = agg.get("NET_dice_mean", float("nan"))
        ed_dice = agg.get("ED_dice_mean", float("nan"))
        et_dice = agg.get("ET_dice_mean", float("nan"))
        latency = agg.get("latency_s_mean", float("nan"))
        lines.append(f"| {cond} | {n_present} | {net_dice:.3f} | {ed_dice:.3f} | {et_dice:.3f} | {latency:.2f} |")
    out_md.write_text("\n".join(lines) + "\n")


def write_dice_bar_chart(summary: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = list(summary["student_by_condition"].keys())
    regions = REGIONS
    fig, ax = plt.subplots(figsize=(max(8, len(conditions) * 0.8), 5))
    width = 0.25
    x = np.arange(len(conditions))
    for i, region in enumerate(regions):
        values = [summary["student_by_condition"][c].get(f"{region}_dice_mean", float("nan")) for c in conditions]
        ax.bar(x + i * width, values, width, label=region)
    ax.set_xticks(x + width)
    ax.set_xticklabels(conditions, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Mean Dice")
    ax.set_title("AdaMM student: Dice by modality combination (real validation cohort)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-training-checkpoint", default=None,
                         help="raw AdaMMTrainableBundle checkpoint from training (e.g. student_main_best.pt) -- "
                              "exported to a deployment-shaped state dict internally before evaluation, "
                              "exactly like the real deployment pipeline does. Mutually exclusive with "
                              "--teacher-training-checkpoint.")
    parser.add_argument("--teacher-training-checkpoint", default=None,
                         help="raw AdaMMTeacher.state_dict() checkpoint (e.g. teacher_main_best.pt). When given "
                              "instead of --student-training-checkpoint, evaluates the TEACHER on the "
                              "complete-modality condition only (the only condition it was trained for), "
                              "writing to teacher_val_results.csv / teacher_evaluation_summary.json -- never "
                              "mixed into the student's own CSV/summary. Pass the SAME --max-val-patients used "
                              "for the student's full evaluation to get directly comparable, identical "
                              "validation cases for the teacher-vs-student comparison.")
    parser.add_argument("--skip-lesion-gating", action="store_true",
                         help="evaluate without LGRM presence-gating even though the checkpoint has a lesion head")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--roi-size", type=int, default=64)
    parser.add_argument("--max-val-patients", type=int, default=0, help="0 = use the full val cohort (24 patients)")
    parser.add_argument("--max-combinations", type=int, default=0,
                         help="0 = all 15; a smaller number for a quick profiling dry run ONLY -- "
                              "combinations are ordered by raw bitmask (1=T1-only ... 15=complete), so "
                              "this does NOT select 'complete' or any other specific condition. "
                              "Use --conditions for that.")
    parser.add_argument("--conditions", default=None,
                         help="comma-separated condition labels to evaluate exactly (e.g. 'complete' or "
                              "'complete,missing_FLAIR') -- overrides --max-combinations. Real bug fixed "
                              "2026-12-05 (independent audit, confirmed): --max-combinations 1 was being "
                              "used elsewhere in this project to mean 'the complete-modality condition', "
                              "but combination id 1 is actually T1-only (first by bitmask order), not "
                              "complete (id 15). Callers that need a specific condition must use this flag.")
    args = parser.parse_args()
    if bool(args.student_training_checkpoint) == bool(args.teacher_training_checkpoint):
        raise ValueError("pass exactly one of --student-training-checkpoint or --teacher-training-checkpoint")

    split = json.loads(SPLIT_PATH.read_text())["split"]
    val_ids = split["val"]
    if args.max_val_patients:
        val_ids = val_ids[: args.max_val_patients]
    print(f"Evaluating on {len(val_ids)} validation patients (never the 39 held-out test patients): {val_ids}")

    if args.teacher_training_checkpoint:
        model_config = AdaMMConfig(base_channels=args.base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
        raw_teacher_checkpoint = Path(args.teacher_training_checkpoint)
        export_dir = ARTIFACT_DIR / "deployment_export"
        teacher_checkpoint = export_teacher_deployment_state_dict(raw_teacher_checkpoint, export_dir / "teacher_deploy.pt", model_config)
        print(f"Exported deployment-shaped teacher checkpoint from {raw_teacher_checkpoint}: {teacher_checkpoint}")
        roi = (args.roi_size, args.roi_size, args.roi_size)
        t0 = time.time()
        teacher_rows = evaluate_teacher_checkpoint(teacher_checkpoint, val_ids, model_config, ARTIFACT_DIR / "teacher_val_results.csv", roi_size=roi)
        elapsed = time.time() - t0
        print(f"Teacher evaluation ran {len(teacher_rows)} patients in {elapsed/60:.1f} min ({elapsed/max(len(teacher_rows),1):.1f}s/case).")
        metric_keys = [k for k in teacher_rows[0].keys() if k not in _NUMERIC_ROW_KEYS_EXCLUDED]
        teacher_summary = {
            "training_checkpoint_path": str(raw_teacher_checkpoint),
            "training_checkpoint_sha256": checkpoint_sha256(raw_teacher_checkpoint),
            "checkpoint_path": str(teacher_checkpoint),
            "checkpoint_sha256": checkpoint_sha256(teacher_checkpoint),
            "teacher_by_condition": {"complete": aggregate_metric_rows(teacher_rows, numeric_keys=metric_keys)},
            "n_val_patients": len(val_ids),
            "val_patient_ids": val_ids,
            "roi_size": list(roi),
            "elapsed_seconds": elapsed,
        }
        (ARTIFACT_DIR / "teacher_evaluation_summary.json").write_text(json.dumps(teacher_summary, indent=2))
        print(json.dumps(teacher_summary, indent=2)[:3000])
        return

    combinations = all_15_combinations()
    if args.conditions:
        wanted = set(args.conditions.split(","))
        combinations = [c for c in combinations if condition_label(c) in wanted]
        found = {condition_label(c) for c in combinations}
        missing = wanted - found
        if missing:
            raise ValueError(f"--conditions named {sorted(missing)}, which do not match any of the 15 real condition labels")
    elif args.max_combinations:
        combinations = combinations[: args.max_combinations]
    print(f"Evaluating {len(combinations)}/{N_COMBINATIONS} modality combinations: {[condition_label(c) for c in combinations]}")

    model_config = AdaMMConfig(base_channels=args.base_channels, n_graph_nodes=32, out_channels=N_LESION_TYPES)
    training_checkpoint = Path(args.student_training_checkpoint)
    export_dir = ARTIFACT_DIR / "deployment_export"
    student_checkpoint, lesion_checkpoint = export_student_deployment_state_dicts(
        training_checkpoint, export_dir / "student_deploy.pt", export_dir / "lesion_head_deploy.pt", model_config,
    )
    print(f"Exported deployment-shaped checkpoints from {training_checkpoint}: {student_checkpoint}, {lesion_checkpoint}")
    if args.skip_lesion_gating:
        lesion_checkpoint = None
    roi = (args.roi_size, args.roi_size, args.roi_size)

    t0 = time.time()
    student_rows = evaluate_checkpoint(
        student_checkpoint, lesion_checkpoint, val_ids, model_config, combinations,
        ARTIFACT_DIR / "student_val_results.csv", roi_size=roi,
    )
    elapsed = time.time() - t0
    print(f"Evaluation ran {len(student_rows)} (patient, condition) cases in {elapsed/60:.1f} min "
          f"({elapsed/max(len(student_rows),1):.1f}s/case).")

    metric_keys = [k for k in student_rows[0].keys() if k not in _NUMERIC_ROW_KEYS_EXCLUDED]
    summary = {
        "training_checkpoint_path": str(training_checkpoint),
        "training_checkpoint_sha256": checkpoint_sha256(training_checkpoint),
        "checkpoint_path": str(student_checkpoint),
        "checkpoint_sha256": checkpoint_sha256(student_checkpoint),
        "lesion_checkpoint_path": str(lesion_checkpoint) if lesion_checkpoint else None,
        "lesion_checkpoint_sha256": checkpoint_sha256(lesion_checkpoint) if lesion_checkpoint and lesion_checkpoint.exists() else None,
        "student_by_condition": {
            condition_label(flags): aggregate_metric_rows([r for r in student_rows if r["condition"] == condition_label(flags)], numeric_keys=metric_keys)
            for flags in combinations
        },
        "n_val_patients": len(val_ids),
        "val_patient_ids": val_ids,
        "n_combinations_evaluated": len(combinations),
        "roi_size": list(roi),
        "elapsed_seconds": elapsed,
    }
    (ARTIFACT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_table(summary, ARTIFACT_DIR / "evaluation_summary.md")
    try:
        write_dice_bar_chart(summary, ARTIFACT_DIR / "evaluation_dice_by_condition.png")
    except Exception as exc:  # pragma: no cover -- chart generation is a nice-to-have, never fails the evaluation run itself
        print(f"Chart generation failed (non-fatal, evaluation data is still saved): {exc}")
    print(json.dumps(summary, indent=2)[:3000])


if __name__ == "__main__":
    main()
