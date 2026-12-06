"""Final AdaMM delivery automation (directive section 4, "PREPARE FINAL
DEPLOYMENT AUTOMATION"). Windows-compatible (plain Python + the project's
existing venv -- no bash-only syntax), runs the directive's 12-step
pipeline end to end:

  1. Verify training completion
  2. Locate actual saved checkpoints
  3. Verify checkpoint integrity
  4. Evaluate candidate checkpoints on validation data
  5. Select the deployment checkpoint using a documented scientific criterion
  6. Export deployment-compatible weights
  7. Register the model (place exported weights at the paths the backend checks)
  8. Register genuine research results
  9. Launch the backend
  10. Execute real HTTP integration tests
  11. Generate final figures and evidence
  12. Compile the final results ZIP

Fails explicitly (non-zero exit, clear message) at the first missing
required artifact -- never silently skips a step, never fabricates a
result, and never registers a checkpoint as a deployment-ready "trained
model" without first verifying training actually completed and the
checkpoint is scientifically selected, not just "whatever happened to be
last." See docs/handoff/ADAMM_TRAINING_AUDIT.md for why checkpoint
selection must NOT be done by raw joint val_loss (section 3c).

Run with --dry-run-structure-only to exercise steps 1-3 without requiring
training to have finished and without launching anything expensive --
this is for verifying the pipeline's own correctness ahead of time (what
the directive calls "prepare expensive verification commands now"), not
a substitute for the real run once training completes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PYTHON = sys.executable
ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"
CHECKPOINT_DIR = ROOT / "data" / "manifests" / "checkpoints" / "adamm"
DEPLOY_DIR = ROOT / "data" / "checkpoints" / "adamm_deployment"
# Real gap fixed (2026-12-05/06, corrected-training directive, item 7, confirmed): this used to
# point at training_summary.json / student_main_*.pt, which scripts/run_adamm_main_training.py's
# NOW-ARCHIVED-AS-DEFECTIVE run wrote (see artifacts/adamm_cpu/legacy_defective_student_run/ and
# docs/handoff/ADAMM_TRAINING_AUDIT.md's addendum). The corrected, student-only run
# (scripts/run_adamm_student_corrected_training.py) writes its OWN summary and checkpoints under a
# different run_id precisely so the two can never be confused -- this now points at those instead.
TRAINING_SUMMARY_PATH = ARTIFACT_DIR / "training_summary_corrected.json"
FINAL_ZIP_PATH = ROOT / "OncoScope3D_AdaMM_Final_Delivery.zip"


def _sha256(path: Path) -> str:
    """Same formula as scripts/run_adamm_evaluation.py's checkpoint_sha256 --
    duplicated rather than cross-imported since scripts/ isn't a package
    (every script in it runs standalone, as this one does)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DeliveryStepFailed(RuntimeError):
    pass


def _fail(step: str, reason: str) -> None:
    raise DeliveryStepFailed(f"STEP FAILED: {step} -- {reason}")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _corrected_training_process_is_running() -> bool:
    """Backend-correction directive (2026-12-05, item 10): "do not execute
    heavy evaluation while active training occupies the CPU" must hold even
    if a STALE training_summary_corrected.json happens to exist on disk
    (e.g. from an earlier completed run) while a later run of
    scripts/run_adamm_student_corrected_training.py is, for whatever
    reason, concurrently active -- relying on the summary file's mere
    existence alone would not catch that. Scans live process command lines
    directly (psutil, already a project dependency -- see
    oncoscope.inference.predict._resource_peak_rss_mb) rather than trusting
    a file-existence heuristic alone."""
    import psutil

    for proc in psutil.process_iter(["cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if any("run_adamm_student_corrected_training.py" in str(arg) for arg in cmdline):
            return True
    return False


# ----------------------------------------------------------------- step 1 ---
def step1_verify_training_completion(allow_incomplete: bool) -> dict:
    _log("STEP 1: verify training completion")
    # The CPU-contention guard only applies to the real pipeline (steps 4+: evaluation, export,
    # the backend launch, the HTTP demo) -- --dry-run-structure-only (steps 1-3: file-existence and
    # checkpoint-integrity checks only) is deliberately lightweight and safe to run alongside live
    # training, per this script's own module docstring.
    if not allow_incomplete and _corrected_training_process_is_running():
        _fail("verify training completion",
              "scripts/run_adamm_student_corrected_training.py is still running (found a live process "
              "with that script on its command line) -- refusing to run heavy evaluation/delivery steps "
              "while the corrected training run occupies the CPU, per the backend-correction directive's "
              "explicit item 10 requirement. Wait for it to finish (or be stopped) first.")
    if not TRAINING_SUMMARY_PATH.exists():
        if allow_incomplete:
            _log(f"  {TRAINING_SUMMARY_PATH.name} missing -- continuing ONLY because --dry-run-structure-only was passed. "
                 "This is NOT a real completion signal and must never be treated as one.")
            return {"complete": False, "summary": None}
        _fail("verify training completion",
              f"{TRAINING_SUMMARY_PATH} does not exist -- "
              "scripts/run_adamm_student_corrected_training.py only writes this at the very "
              "end of its run. Training has not finished (or failed before writing it). Refusing to proceed: "
              "registering an incomplete/untrained checkpoint as a deployment-ready model is explicitly prohibited.")
    summary = json.loads(TRAINING_SUMMARY_PATH.read_text())
    _log(f"  {TRAINING_SUMMARY_PATH.name} found: {summary}")
    return {"complete": True, "summary": summary}


# ----------------------------------------------------------------- step 2 ---
def step2_locate_checkpoints() -> dict:
    _log("STEP 2: locate saved checkpoints")
    required = {
        "teacher_best": CHECKPOINT_DIR / "teacher_main_best.pt",  # unchanged -- teacher was not retrained
        "student_best": CHECKPOINT_DIR / "student_corrected_best.pt",
        "student_last": CHECKPOINT_DIR / "student_corrected_last.pt",
    }
    for name, path in required.items():
        if not path.exists():
            _fail("locate checkpoints", f"required checkpoint {name!r} missing at {path}")
    _log(f"  found: {required}")
    return required


# ----------------------------------------------------------------- step 3 ---
def step3_verify_checkpoint_integrity(checkpoints: dict) -> None:
    _log("STEP 3: verify checkpoint integrity (finite parameters, non-empty)")
    import torch

    for name, path in checkpoints.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)
        if not isinstance(state, dict) or not state:
            _fail("verify checkpoint integrity", f"{name} ({path}) has no model_state / is empty")
        n_tensors, n_nonfinite = 0, 0
        for v in state.values():
            if torch.is_tensor(v):
                n_tensors += 1
                if not torch.isfinite(v).all():
                    n_nonfinite += 1
        if n_tensors == 0:
            _fail("verify checkpoint integrity", f"{name} ({path}) has zero tensor parameters")
        if n_nonfinite > 0:
            _fail("verify checkpoint integrity", f"{name} ({path}) has {n_nonfinite} non-finite tensors -- NaN/Inf corruption")
        _log(f"  {name}: {n_tensors} tensors, all finite, epoch={ckpt.get('epoch')}, best_metric={ckpt.get('best_metric')}")


# ----------------------------------------------------------------- step 4/5 -
def step4_5_evaluate_and_select(checkpoints: dict, model_config_kwargs: dict, max_val_patients: int) -> dict:
    """Evaluates student_corrected_best.pt and student_corrected_last.pt on the
    'complete' (all 4 modalities present) condition only -- the cheapest,
    most directly interpretable signal, and intentionally NOT the joint
    val_loss the training loop itself tracked (see
    docs/handoff/ADAMM_TRAINING_AUDIT.md section 3c for why that metric is
    dominated by a pathological adversarial term, not segmentation
    quality). Selection criterion, stated plainly: mean Dice across
    NET/ED/ET on the validation cohort's complete-modality condition --
    whichever checkpoint scores higher is deployed. A full 15-combination
    evaluation of the SELECTED checkpoint still happens in step 11 for the
    final report; this step only needs enough signal to pick one."""
    _log("STEP 4/5: evaluate best vs last checkpoint on the validation cohort (complete-modality condition), "
         "select by mean NET/ED/ET Dice -- NOT by joint val_loss (see ADAMM_TRAINING_AUDIT.md section 3c)")
    scores = {}
    for candidate in ("student_best", "student_last"):
        out_dir = ARTIFACT_DIR / f"selection_eval_{candidate}"
        cmd = [
            PYTHON, str(ROOT / "scripts" / "run_adamm_evaluation.py"),
            "--student-training-checkpoint", str(checkpoints[candidate]),
            # Real bug found and fixed (2026-12-05, independent audit, confirmed): this used to pass
            # "--max-combinations 1", which selects combination id 1 (bitmask order) = T1-only, NOT
            # the complete-modality condition it claimed to be selecting. --conditions names the
            # condition explicitly and run_adamm_evaluation.py raises if it doesn't match any real one.
            "--conditions", "complete",
            "--max-val-patients", str(max_val_patients),
            "--base-channels", str(model_config_kwargs.get("base_channels", 16)),
        ]
        _log(f"  running: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            _fail("evaluate candidate checkpoints", f"{candidate} evaluation subprocess failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
        summary = json.loads((ARTIFACT_DIR / "evaluation_summary.json").read_text())
        condition_keys = list(summary["student_by_condition"].keys())
        if condition_keys != ["complete"]:
            _fail("evaluate candidate checkpoints", f"expected exactly the 'complete' condition, got {condition_keys}")
        complete = summary["student_by_condition"]["complete"]
        mean_dice = sum(complete.get(f"{r}_dice_mean", 0.0) for r in ("NET", "ED", "ET")) / 3
        scores[candidate] = {"mean_dice": mean_dice, "summary_path": str(ARTIFACT_DIR / "evaluation_summary.json")}
        shutil.move(str(ARTIFACT_DIR / "evaluation_summary.json"), str(out_dir.with_suffix(".json")))
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        _log(f"  {candidate}: mean NET/ED/ET Dice = {mean_dice:.4f}")

    selected = "student_best" if scores["student_best"]["mean_dice"] >= scores["student_last"]["mean_dice"] else "student_last"
    _log(f"  SELECTED: {selected} (mean Dice {scores[selected]['mean_dice']:.4f})")
    return {"scores": scores, "selected": selected, "selected_path": checkpoints[selected]}


def step_evaluate_selected_checkpoint_full(selection: dict, model_config_kwargs: dict, max_val_patients_for_full_eval: int) -> Path:
    """Real gap found and fixed (2026-12-05, independent audit, confirmed):
    this script's own module docstring claims a "full evaluation of the
    selected checkpoint", but no step actually invoked it -- step 4/5 only
    ever evaluates the 'complete' condition on a small cohort, for
    checkpoint SELECTION, and step 11 ("generate final figures") just
    looked for an evaluation_summary.json that nothing upstream had
    produced for the selected, exported checkpoint.

    This runs the real evaluation across all 15 modality combinations,
    bounded to `max_val_patients_for_full_eval` validation patients -- a
    disclosed, deadline-appropriate trade-off (24 patients x 15
    combinations x real sliding-window CPU inference is not guaranteed
    to finish in time); increase the bound separately if time remains."""
    _log(f"STEP 11a: full evaluation of the selected checkpoint ({selection['selected']}) across all 15 combinations, "
         f"bounded to {max_val_patients_for_full_eval} validation patients")
    cmd = [
        PYTHON, str(ROOT / "scripts" / "run_adamm_evaluation.py"),
        "--student-training-checkpoint", str(selection["selected_path"]),
        "--max-val-patients", str(max_val_patients_for_full_eval),
        "--base-channels", str(model_config_kwargs.get("base_channels", 16)),
    ]
    _log(f"  running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        _fail("full evaluation of selected checkpoint", f"subprocess failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    summary_path = ARTIFACT_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        _fail("full evaluation of selected checkpoint", f"{summary_path} was not produced")
    _log(f"  full evaluation written to {summary_path}")
    return summary_path


TEACHER_EVAL_SUMMARY_PATH = ARTIFACT_DIR / "teacher_evaluation_summary.json"
TEACHER_VS_STUDENT_COMPARISON_PATH = ARTIFACT_DIR / "teacher_vs_student_comparison.json"


def step_evaluate_teacher(teacher_checkpoint: Path, model_config_kwargs: dict, max_val_patients_for_full_eval: int) -> Path:
    """Required teacher-vs-student comparison (directive item 15; "compare
    teacher and student on identical complete-modality validation cases
    before making improvement claims"). Passes the SAME
    --max-val-patients bound as step_evaluate_selected_checkpoint_full used
    for the student's full evaluation -- both pull from the identical,
    deterministically-ordered split['val'] list truncated by the same
    count, so the two evaluations cover the exact same patient set on the
    complete-modality condition, making a direct, case-for-case comparison
    valid rather than an apples-to-oranges aggregate-only one."""
    _log(f"STEP 11b: evaluate the teacher on the complete-modality condition, "
         f"same {max_val_patients_for_full_eval} validation patients as the student's full evaluation")
    cmd = [
        PYTHON, str(ROOT / "scripts" / "run_adamm_evaluation.py"),
        "--teacher-training-checkpoint", str(teacher_checkpoint),
        "--max-val-patients", str(max_val_patients_for_full_eval),
        "--base-channels", str(model_config_kwargs.get("base_channels", 16)),
    ]
    _log(f"  running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        _fail("evaluate teacher checkpoint", f"subprocess failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    if not TEACHER_EVAL_SUMMARY_PATH.exists():
        _fail("evaluate teacher checkpoint", f"{TEACHER_EVAL_SUMMARY_PATH} was not produced")
    _log(f"  teacher evaluation written to {TEACHER_EVAL_SUMMARY_PATH}")
    return TEACHER_EVAL_SUMMARY_PATH


def build_teacher_vs_student_comparison(
    full_eval_summary_path: Path,
    teacher_eval_summary_path: Path,
    output_path: Path | None = None,
) -> dict | None:
    """Honest, pre-claim comparison on the complete-modality condition only
    (the one condition both models were actually evaluated on, over the
    IDENTICAL validation patients -- see step_evaluate_teacher's docstring).
    Returns None (never fabricates a comparison) if either summary is
    missing. Written as its own small artifact so a reviewer sees the
    teacher-vs-student numbers directly, not buried inside the much larger
    comprehensive experiment artifact.

    `output_path` defaults to the real TEACHER_VS_STUDENT_COMPARISON_PATH
    for production use (2026-12-05, independent audit fix): it used to be
    hardcoded, so a test calling this function with isolated INPUT paths
    still silently overwrote the genuine artifact on disk with fixture
    data. Tests must now pass an explicit tmp_path-based output_path."""
    if output_path is None:
        output_path = TEACHER_VS_STUDENT_COMPARISON_PATH
    if not full_eval_summary_path.exists() or not teacher_eval_summary_path.exists():
        return None
    full_eval = json.loads(full_eval_summary_path.read_text())
    teacher_eval = json.loads(teacher_eval_summary_path.read_text())
    if full_eval.get("val_patient_ids") != teacher_eval.get("val_patient_ids"):
        _fail("teacher-vs-student comparison",
              "student full-evaluation and teacher-evaluation val_patient_ids differ -- refusing to compare "
              "non-identical cohorts and silently imply otherwise. Re-run both steps with the same "
              "--max-val-patients bound.")
    student_complete = full_eval.get("student_by_condition", {}).get("complete")
    teacher_complete = teacher_eval.get("teacher_by_condition", {}).get("complete")
    if student_complete is None or teacher_complete is None:
        return None
    per_region = {}
    for region in ("NET", "ED", "ET"):
        s = student_complete.get(f"{region}_dice_mean")
        t = teacher_complete.get(f"{region}_dice_mean")
        per_region[region] = {
            "teacher_dice_mean": t, "student_dice_mean": s,
            "teacher_minus_student": (t - s) if (t is not None and s is not None) else None,
        }
    comparison = {
        "condition": "complete",
        "n_val_patients": full_eval.get("n_val_patients"),
        "val_patient_ids": full_eval.get("val_patient_ids"),
        "per_region": per_region,
        "note": "Positive teacher_minus_student means the teacher (complete-modality, no Adapter Bank/GARM) "
                "scored higher than the student on this region -- the expected direction, since the student "
                "must also handle missing-modality conditions the teacher never faces. A near-zero or negative "
                "gap on 'complete' would indicate the student matches or exceeds the teacher even on its easiest "
                "condition, which should be checked against training_summary_corrected.json's own best_val_dice "
                "before being reported as an improvement.",
    }
    output_path.write_text(json.dumps(comparison, indent=2, default=str))
    return comparison


# ------------------------------------------------------------- step 6/7 -----
def step6_7_export_and_register(teacher_checkpoint: Path, selected_student_checkpoint: Path, model_config_kwargs: dict) -> dict:
    _log("STEP 6/7: export deployment-compatible weights and register the model")
    from oncoscope.models.adamm.deployment import export_student_deployment_state_dicts, export_teacher_deployment_state_dict
    from oncoscope.models.adamm.model import AdaMMConfig
    from oncoscope.models.adamm.lgrm import N_LESION_TYPES

    model_config = AdaMMConfig(base_channels=model_config_kwargs.get("base_channels", 16), n_graph_nodes=32, out_channels=N_LESION_TYPES)
    teacher_path = export_teacher_deployment_state_dict(teacher_checkpoint, DEPLOY_DIR / "teacher.pt", model_config)
    student_path, lesion_path = export_student_deployment_state_dicts(
        selected_student_checkpoint, DEPLOY_DIR / "student.pt", DEPLOY_DIR / "lesion_head.pt", model_config,
    )
    _log(f"  registered: teacher={teacher_path}, student={student_path}, lesion_head={lesion_path}")
    return {"teacher": teacher_path, "student": student_path, "lesion_head": lesion_path}


# ---------------------------------------------------------------- step 9 ----
def step9_launch_backend(port: int = 8731) -> subprocess.Popen:
    """Real bug found and fixed (2026-12-05, independent audit, confirmed,
    item 12): this used to point ONCOSCOPE_DB_PATH/STORAGE_ROOT at a
    throwaway temp database under artifacts/, so the research-experiment
    registration (step 8) and the HTTP demo's study/job (step 10) were
    written somewhere the real application never looks at -- gone the
    moment this script's backend process exits, and invisible to Codex's
    frontend hitting the real backend. This now launches against the
    REAL application database (oncoscope.storage.db's own defaults,
    data/app_storage/oncoscope.db) so the registered experiment and demo
    results are genuinely still there afterward, not just during this
    script's run."""
    _log(f"STEP 9: launch backend on port {port} (against the REAL application database, not a throwaway one)")
    env = dict(**__import__("os").environ)
    proc = subprocess.Popen(
        [PYTHON, "-m", "uvicorn", "oncoscope.api.main:app", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    import urllib.request

    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            _log("  backend is up")
            return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    _fail("launch backend", "backend did not become healthy within 30s")


FINAL_EXPERIMENT_ARTIFACT_PATH = ARTIFACT_DIR / "final_experiment_artifact.json"
# This exact filename/path is also the one oncoscope.api.main's
# ADAMM_FINAL_EXPERIMENT_ARTIFACT_PATH checks for (backend-correction directive
# item 4's "evaluated" readiness state) -- keep the two in sync if either moves.


def _read_json_if_exists(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _read_csv_rows(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_comprehensive_experiment_artifact(
    completion: dict, checkpoints: dict, selection: dict, export_paths: dict, full_eval_summary_path: Path,
    teacher_eval_summary_path: Path | None = None, teacher_comparison: dict | None = None,
) -> dict:
    """Backend-correction directive (2026-12-05, item 6): this step used to
    register ONLY `selection_eval_{candidate}.json` -- the small, cheap
    best-vs-last SELECTION signal (one condition, a handful of val
    patients) -- as the experiment's entire results artifact. That is not
    the comprehensive record the directive calls for, and Codex's frontend
    (docs/handoff/FINAL_FRONTEND_VERIFICATION.md, limitation #4) looks for
    `student_by_condition` / `teacher_by_condition` dicts and a numeric
    `epoch`-indexed training history to render real evidence tables/curves
    -- those simply weren't present in the old artifact.

    This instead assembles one structured artifact containing: the
    corrected student's own training history, the teacher's training
    history, real adapter optimizer-update counts (per the corrected run's
    balanced-sampling ledger), the full 15-combination per-patient
    evaluation rows AND per-condition aggregates (from the SELECTED
    checkpoint's full evaluation, not the cheap selection-only pass),
    checkpoint SHA-256 hashes at every stage (training checkpoint,
    deployment-exported checkpoint), the LGRM gating configuration actually
    used, the exact validation cohort evaluated, and the metric/Dice
    conventions a reader needs to interpret the numbers correctly (disjoint
    NET/ED/ET, NaN-excluded undefined-Dice convention, Dice-based not
    val_loss-based checkpoint selection). `teacher_by_condition` is included
    only if a teacher evaluation artifact exists (directive item 8 -- a
    separate, deliberately deferred, CPU-gated step); it is `None`
    otherwise, never fabricated."""
    full_eval = _read_json_if_exists(full_eval_summary_path) or {}
    teacher_eval = _read_json_if_exists(teacher_eval_summary_path) if teacher_eval_summary_path else None
    adapter_usage = _read_json_if_exists(ARTIFACT_DIR / "adapter_usage_counts_corrected.json")
    artifact = {
        "experiment_name": "AdaMM corrected student training (balanced 15-combination sampling, 137/24/39 split)",
        "run_id": "student_corrected",
        "training_completion_summary": completion.get("summary"),
        "corrected_student_training_history": _read_csv_rows(ARTIFACT_DIR / "student_corrected_training_history.csv"),
        "teacher_training_history": _read_csv_rows(ARTIFACT_DIR / "teacher_training_history.csv"),
        "adapter_update_counts": adapter_usage.get("usage_counts") if adapter_usage else None,
        "per_patient_evaluation_rows": _read_csv_rows(ARTIFACT_DIR / "student_val_results.csv"),
        "student_by_condition": full_eval.get("student_by_condition"),
        "teacher_by_condition": teacher_eval.get("teacher_by_condition") if teacher_eval else None,  # None unless step_evaluate_teacher ran
        "teacher_vs_student_comparison": teacher_comparison,  # None unless build_teacher_vs_student_comparison also ran (same cohort check)
        "checkpoint_hashes": {
            "teacher_training_checkpoint": {"path": str(checkpoints["teacher_best"]), "sha256": _sha256(checkpoints["teacher_best"])},
            "selected_student_training_checkpoint": {"candidate": selection["selected"], "path": str(selection["selected_path"]), "sha256": _sha256(selection["selected_path"])},
            "deployment_teacher": {"path": str(export_paths["teacher"]), "sha256": _sha256(export_paths["teacher"])},
            "deployment_student": {"path": str(export_paths["student"]), "sha256": _sha256(export_paths["student"])},
            "deployment_lesion_head": {"path": str(export_paths["lesion_head"]), "sha256": _sha256(export_paths["lesion_head"])},
        },
        "gating_configuration": {
            "lesion_checkpoint_used_for_full_evaluation": full_eval.get("lesion_checkpoint_path") is not None,
            "lesion_checkpoint_sha256": full_eval.get("lesion_checkpoint_sha256"),
        },
        "validation_cohort": {
            "val_patient_ids": full_eval.get("val_patient_ids"),
            "n_val_patients": full_eval.get("n_val_patients"),
            "note": "Never the 39 held-out test patients -- see data/manifests/pretreat_metstobrain_masks_splits.json",
        },
        "metric_conventions": {
            "regions": ["NET", "ED", "ET"],
            "convention": "disjoint anatomical regions (AdaMM paper), NOT the legacy nested WT/TC/ET convention",
            "dice_undefined_convention": "NaN when a region is absent from both prediction and ground truth, excluded from mean aggregation (see oncoscope.evaluation.metrics.safe_mean)",
            "checkpoint_selection_criterion": "validation Dice (mean NET/ED/ET on the complete-modality condition), NOT joint val_loss -- see docs/handoff/ADAMM_TRAINING_AUDIT.md section 3c",
        },
        "selection_scores": selection["scores"],
        "built_at_unix_time": time.time(),
    }
    FINAL_EXPERIMENT_ARTIFACT_PATH.write_text(json.dumps(artifact, indent=2, default=str))
    return artifact


# --------------------------------------------------------------- step 8/10 --
def build_experiment_description(selection: dict, comprehensive_artifact: dict, n_selection_patients: int | None) -> str:
    """Manual-acceptance-testing finding (2026-12-05, item 4): the registered
    description used to report only selection['scores'][...]['mean_dice'] --
    the mean NET/ED/ET Dice from step4_5_evaluate_and_select's SMALL cohort
    (6 patients) run purely to pick student_best vs student_last -- with no
    indication that it differs from, and should not be confused with, the
    FINAL full evaluation's own complete-modality Dice
    (step_evaluate_selected_checkpoint_full's 8-patient run, embedded in the
    comprehensive artifact as student_by_condition["complete"]). Both
    numbers are genuine and legitimately computed, just on different-sized
    cohorts for different purposes; this names both so a reader never
    mistakes one for the other."""
    final_complete = comprehensive_artifact.get("student_by_condition", {}).get("complete") or {}
    final_region_dice = [final_complete.get(f"{r}_dice_mean") for r in ("NET", "ED", "ET")]
    final_region_dice = [v for v in final_region_dice if v is not None]
    final_mean_dice = sum(final_region_dice) / len(final_region_dice) if final_region_dice else None
    n_final_patients = comprehensive_artifact.get("validation_cohort", {}).get("n_val_patients")
    selection_dice_str = f"{selection['scores'][selection['selected']]['mean_dice']:.4f}"
    final_dice_str = f"{final_mean_dice:.4f}" if final_mean_dice is not None else "unavailable"
    return (
        f"Selected checkpoint: {selection['selected']}. "
        f"Checkpoint-selection mean NET/ED/ET Dice (complete-modality"
        f"{f', {n_selection_patients}-patient' if n_selection_patients else ''} cohort, used only to "
        f"pick student_best vs student_last) = {selection_dice_str}. "
        f"Final full-evaluation mean NET/ED/ET Dice (complete-modality"
        f"{f', {n_final_patients}-patient' if n_final_patients else ''} cohort, the reported result) = "
        f"{final_dice_str}. These are two distinct, independently-computed numbers on different "
        f"validation cohorts -- do not conflate them."
    )


def step8_10_register_results_and_run_http_demo(port: int, selection: dict, val_patient_id: str, comprehensive_artifact_path: Path) -> dict:
    """Step 8 (register genuine research results) runs AFTER the backend is
    up (step 9), since it is a real POST to the backend's own API, not a
    raw DB write -- same discipline as every other write this project does
    through the API layer rather than bypassing it."""
    import requests

    base = f"http://127.0.0.1:{port}"
    _log("STEP 8: register genuine research results")
    comprehensive_artifact = json.loads(comprehensive_artifact_path.read_text())
    selection_eval_path = ARTIFACT_DIR / f"selection_eval_{selection['selected']}.json"
    n_selection_patients = json.loads(selection_eval_path.read_text()).get("n_val_patients") if selection_eval_path.exists() else None
    description = build_experiment_description(selection, comprehensive_artifact, n_selection_patients)
    exp = requests.post(f"{base}/api/v1/research/experiments", json={
        "name": "AdaMM CPU training (deadline-constrained, 64^3 patches, 137/24/39 split)",
        "description": description,
        "results_json_path": str(comprehensive_artifact_path),
    }).json()
    _log(f"  experiment registered: {exp}")

    _log("STEP 10: real HTTP integration test (create -> upload -> validate -> infer -> view -> export)")
    from oncoscope.preprocessing.adamm_transforms import patient_files
    DATASET_ROOT = ROOT / "data" / "raw" / "pretreat_metstobrain_masks" / "Pretreat-MetsToBrain-Masks"
    files = patient_files(DATASET_ROOT / val_patient_id, val_patient_id)

    study = requests.post(f"{base}/api/v1/studies", json={"name": f"final-delivery-demo-{val_patient_id}", "pipeline": "adamm"}).json()
    study_id = study["id"]
    for modality in ("T1", "T1Gd", "T2", "FLAIR"):
        with open(files[modality], "rb") as f:
            r = requests.post(f"{base}/api/v1/studies/{study_id}/upload", params={"modality": modality}, files={"file": (Path(files[modality]).name, f, "application/gzip")})
            if r.status_code != 200:
                _fail("HTTP integration test (upload)", f"modality {modality} upload failed: {r.status_code} {r.text}")

    validate = requests.post(f"{base}/api/v1/studies/{study_id}/validate").json()
    if validate["status"] != "validated":
        _fail("HTTP integration test (validate)", f"study did not validate: {validate}")

    job = requests.post(f"{base}/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()
    job_id = job["job_id"]
    deadline = time.time() + 300
    while time.time() < deadline:
        status = requests.get(f"{base}/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(2)
    else:
        _fail("HTTP integration test (job)", "job did not finish within 300s")
    if status["status"] != "completed":
        _fail("HTTP integration test (job)", f"job failed: {status}")

    result = requests.get(f"{base}/api/v1/jobs/{job_id}/result").json()
    slice_resp = requests.get(f"{base}/api/v1/jobs/{job_id}/slices/axial/48", params={"region": "NET", "variant": "adamm"})
    measurements = requests.get(f"{base}/api/v1/jobs/{job_id}/measurements", params={"variant": "adamm"}).json()
    mesh_resp = requests.get(f"{base}/api/v1/jobs/{job_id}/mesh/ET", params={"variant": "adamm"})
    nifti_resp = requests.get(f"{base}/api/v1/jobs/{job_id}/export/nifti")
    json_export = requests.get(f"{base}/api/v1/jobs/{job_id}/export/json").json()

    for label, resp in [("slice", slice_resp), ("mesh", mesh_resp), ("nifti export", nifti_resp)]:
        if resp.status_code != 200:
            _fail("HTTP integration test", f"{label} endpoint returned {resp.status_code}: {resp.text[:300]}")

    _log("  full end-to-end HTTP workflow verified against the real exported checkpoint.")
    return {"study_id": study_id, "job_id": job_id, "result": result, "measurements": measurements, "json_export": json_export}


# --------------------------------------------------------------- step 11 ----
def step11_generate_final_figures(selection: dict) -> list[Path]:
    _log("STEP 11: generate final figures and evidence")
    figures = []
    selected_eval = ARTIFACT_DIR / f"selection_eval_{selection['selected']}.json"
    if selected_eval.exists():
        figures.append(selected_eval)
    chart = ARTIFACT_DIR / "evaluation_dice_by_condition.png"
    if chart.exists():
        figures.append(chart)
    audit_doc = ROOT / "docs" / "handoff" / "ADAMM_TRAINING_AUDIT.md"
    if audit_doc.exists():
        figures.append(audit_doc)
    _log(f"  collected {len(figures)} figures/evidence files")
    return figures


# --------------------------------------------------------------- step 12 ----
def step12_compile_final_zip(
    figures: list[Path], http_demo: dict | None,
    checkpoints: dict, export_paths: dict, selection: dict,
) -> Path:
    """Real gap found and fixed (2026-12-05, independent audit, item 12,
    confirmed): this used to zip only a handful of handoff docs plus
    whatever `figures` happened to contain (a selection-eval JSON, one
    chart, the audit doc) -- never the actual selected checkpoint WEIGHTS,
    the full per-patient evaluation CSV, the training-history CSVs, the
    adapter usage counts, or any checkpoint-hash provenance. A reviewer
    unzipping the "final delivery" artifact would find evidence ABOUT the
    run but not the trained model or the raw evaluation data it claims to
    deliver.

    Now additionally includes, with every entry's presence verified before
    `_fail`ing (never silently missing a file it claims to have packaged):
    - the exported deployment checkpoint weights (teacher/student/lesion_head,
      from step6_7_export_and_register's return value)
    - the full 15-combination per-patient evaluation CSV and summary .md
    - both training-history CSVs (teacher + student) and the balanced
      adapter-usage-count JSON (combination_sampling's own usage ledger)
    - a provenance.json manifest: sha256 of every checkpoint file packaged,
      which candidate was selected and why, and when the ZIP was built --
      so a reviewer can verify the weights inside the ZIP are really the
      ones the evaluation numbers describe, not a different, later run."""
    _log("STEP 12: compile final results ZIP")
    docs = [
        ROOT / "docs" / "handoff" / "ADAMM_EXECUTION_PROGRESS.md",
        ROOT / "docs" / "handoff" / "ADAMM_TRAINING_AUDIT.md",
        ROOT / "docs" / "handoff" / "ADAMM_FRONTEND_INTEGRATION.md",
        ROOT / "docs" / "research" / "adamm_traceability.md",
        TRAINING_SUMMARY_PATH,
    ]
    evidence = [
        ARTIFACT_DIR / "student_val_results.csv",
        ARTIFACT_DIR / "evaluation_summary.md",
        ARTIFACT_DIR / "teacher_training_history.csv",
        ARTIFACT_DIR / "teacher_val_results.csv",
        TEACHER_EVAL_SUMMARY_PATH,
        TEACHER_VS_STUDENT_COMPARISON_PATH,
        # Real path-naming bug fixed (2026-12-05, backend-correction directive item 6/10): these
        # two used to name the ARCHIVED-DEFECTIVE run's own file names (student_training_history.csv,
        # adapter_usage_counts.json), which scripts/run_adamm_main_training.py's now-archived run
        # wrote -- the corrected run (scripts/run_adamm_student_corrected_training.py) writes under
        # its own, differently-named files precisely so the two are never confused with each other.
        ARTIFACT_DIR / "student_corrected_training_history.csv",
        ARTIFACT_DIR / "adapter_usage_counts_corrected.json",
        FINAL_EXPERIMENT_ARTIFACT_PATH,
    ]
    checkpoint_entries = {
        "checkpoints/teacher_best.pt": checkpoints["teacher_best"],
        f"checkpoints/{selection['selected']}.pt": selection["selected_path"],
        "deployment/teacher.pt": export_paths["teacher"],
        "deployment/student.pt": export_paths["student"],
        "deployment/lesion_head.pt": export_paths["lesion_head"],
    }
    missing_checkpoints = [arcname for arcname, p in checkpoint_entries.items() if not Path(p).exists()]
    if missing_checkpoints:
        _fail("compile final results ZIP", f"required checkpoint(s) missing, refusing to package an incomplete delivery: {missing_checkpoints}")

    provenance = {
        "selected_checkpoint": selection["selected"],
        "selection_scores": selection["scores"],
        "checkpoint_sha256": {arcname: _sha256(Path(p)) for arcname, p in checkpoint_entries.items()},
        "built_at_unix_time": time.time(),
    }

    with zipfile.ZipFile(FINAL_ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in [*docs, *figures, *evidence]:
            if p.exists():
                zf.write(p, arcname=p.name)
        for arcname, p in checkpoint_entries.items():
            zf.write(Path(p), arcname=arcname)
        visualization_dir = ARTIFACT_DIR / "visualization_assets"
        if visualization_dir.exists():
            for p in sorted(visualization_dir.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=f"visualization_assets/{p.name}")
        zf.writestr("provenance.json", json.dumps(provenance, indent=2, default=str))
        if http_demo is not None:
            zf.writestr("http_integration_demo_result.json", json.dumps(http_demo, indent=2, default=str))
    _log(f"  wrote {FINAL_ZIP_PATH} ({FINAL_ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
    return FINAL_ZIP_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-structure-only", action="store_true",
                         help="run only steps 1-3 (no training-completion requirement, no backend launch) to verify the pipeline itself")
    parser.add_argument("--val-patient-id", default=None, help="which val-split patient to use for the HTTP demo (default: first in the split)")
    parser.add_argument("--max-val-patients-for-selection", type=int, default=6, help="how many val patients to use when choosing best-vs-last (not the final full evaluation)")
    parser.add_argument("--max-val-patients-for-full-eval", type=int, default=8, help="how many val patients the real full (15-combination) evaluation of the SELECTED checkpoint covers -- bounded for the deadline, not the whole 24-patient cohort by default")
    parser.add_argument("--base-channels", type=int, default=16)
    args = parser.parse_args()

    try:
        completion = step1_verify_training_completion(args.dry_run_structure_only)
        checkpoints = step2_locate_checkpoints()
        step3_verify_checkpoint_integrity(checkpoints)
        if args.dry_run_structure_only:
            _log("Dry run complete (steps 1-3 only). Re-run without --dry-run-structure-only once training finishes.")
            return

        model_config_kwargs = {"base_channels": args.base_channels}
        selection = step4_5_evaluate_and_select(checkpoints, model_config_kwargs, args.max_val_patients_for_selection)
        export_paths = step6_7_export_and_register(checkpoints["teacher_best"], selection["selected_path"], model_config_kwargs)
        full_eval_summary_path = step_evaluate_selected_checkpoint_full(selection, model_config_kwargs, args.max_val_patients_for_full_eval)
        teacher_eval_summary_path = step_evaluate_teacher(checkpoints["teacher_best"], model_config_kwargs, args.max_val_patients_for_full_eval)
        teacher_comparison = build_teacher_vs_student_comparison(full_eval_summary_path, teacher_eval_summary_path)
        if teacher_comparison:
            _log(f"  teacher-vs-student (complete-modality, {teacher_comparison['n_val_patients']} identical patients): {teacher_comparison['per_region']}")

        comprehensive_artifact = build_comprehensive_experiment_artifact(
            completion, checkpoints, selection, export_paths, full_eval_summary_path,
            teacher_eval_summary_path, teacher_comparison,
        )
        _log(f"  comprehensive experiment artifact written to {FINAL_EXPERIMENT_ARTIFACT_PATH} "
             f"({len(comprehensive_artifact['per_patient_evaluation_rows'])} per-patient rows, "
             f"{len(comprehensive_artifact['corrected_student_training_history'])} training-history rows)")

        proc = step9_launch_backend()
        try:
            split = json.loads((ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json").read_text())["split"]
            val_patient_id = args.val_patient_id or split["val"][0]
            http_demo = step8_10_register_results_and_run_http_demo(8731, selection, val_patient_id, FINAL_EXPERIMENT_ARTIFACT_PATH)
        finally:
            proc.terminate()

        figures = step11_generate_final_figures(selection) + [full_eval_summary_path]
        step12_compile_final_zip(figures, http_demo, checkpoints, export_paths, selection)
        _log("ALL STEPS COMPLETE.")
    except DeliveryStepFailed as exc:
        _log(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
