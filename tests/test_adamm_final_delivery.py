"""Regression tests for scripts/run_adamm_final_delivery.py's ZIP-compilation
step (2026-12-05, independent audit, item 12, confirmed real gap): the
final delivery ZIP used to contain only a handful of handoff docs and
whatever evaluation evidence happened to exist -- never the actual selected
checkpoint weights, training-history CSVs, or any checkpoint-hash
provenance. Only step12_compile_final_zip is unit-tested here (not the
rest of the 12-step pipeline, which shells out to real subprocesses and a
live backend -- out of scope for a fast unit test; exercised manually via
--dry-run-structure-only per this script's own module docstring)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_adamm_final_delivery as delivery  # noqa: E402


def _write_fake_checkpoint(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": {"w": torch.ones(2, 2)}}, path)
    return path


def _patch_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(delivery, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(delivery, "FINAL_ZIP_PATH", tmp_path / "final.zip")
    monkeypatch.setattr(delivery, "TRAINING_SUMMARY_PATH", tmp_path / "artifacts" / "training_summary.json")
    # Independent audit fix (2026-12-05): this constant is a write target used by
    # build_teacher_vs_student_comparison. It is bound at import time from the real
    # ARTIFACT_DIR, so patching ARTIFACT_DIR alone does NOT redirect it -- a test that
    # forgot this line previously overwrote the genuine research artifact on disk.
    monkeypatch.setattr(delivery, "TEACHER_VS_STUDENT_COMPARISON_PATH", tmp_path / "artifacts" / "teacher_vs_student_comparison.json")
    delivery.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _fake_selection(tmp_path) -> dict:
    return {
        "selected": "student_best",
        "selected_path": _write_fake_checkpoint(tmp_path / "student_main_best.pt"),
        "scores": {"student_best": {"mean_dice": 0.5}, "student_last": {"mean_dice": 0.4}},
    }


def test_step12_zip_contains_checkpoint_weights_and_a_matching_provenance_manifest(tmp_path, monkeypatch):
    _patch_dirs(monkeypatch, tmp_path)
    checkpoints = {"teacher_best": _write_fake_checkpoint(tmp_path / "teacher_main_best.pt")}
    export_paths = {
        "teacher": _write_fake_checkpoint(tmp_path / "deploy_teacher.pt"),
        "student": _write_fake_checkpoint(tmp_path / "deploy_student.pt"),
        "lesion_head": _write_fake_checkpoint(tmp_path / "deploy_lesion_head.pt"),
    }
    selection = _fake_selection(tmp_path)

    zip_path = delivery.step12_compile_final_zip([], None, checkpoints, export_paths, selection)

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for expected in (
            "checkpoints/teacher_best.pt", "checkpoints/student_best.pt",
            "deployment/teacher.pt", "deployment/student.pt", "deployment/lesion_head.pt",
            "provenance.json",
        ):
            assert expected in names, f"{expected} missing from final delivery ZIP"

        provenance = json.loads(zf.read("provenance.json"))
        assert provenance["selected_checkpoint"] == "student_best"
        # every checkpoint actually packaged must have a matching sha256 entry, proving the
        # provenance manifest describes the SAME bytes that are inside the ZIP, not a stale record.
        for arcname in ("checkpoints/teacher_best.pt", "checkpoints/student_best.pt",
                        "deployment/teacher.pt", "deployment/student.pt", "deployment/lesion_head.pt"):
            assert arcname in provenance["checkpoint_sha256"]
            expected_sha = delivery._sha256(Path(
                {"checkpoints/teacher_best.pt": checkpoints["teacher_best"],
                 "checkpoints/student_best.pt": selection["selected_path"],
                 "deployment/teacher.pt": export_paths["teacher"],
                 "deployment/student.pt": export_paths["student"],
                 "deployment/lesion_head.pt": export_paths["lesion_head"]}[arcname]
            ))
            assert provenance["checkpoint_sha256"][arcname] == expected_sha


def test_step12_refuses_to_package_a_zip_missing_a_required_checkpoint(tmp_path, monkeypatch):
    """Mirrors this script's own stated discipline ("never registers an untrained checkpoint as
    successful") -- a final delivery ZIP missing one of its required checkpoint weights must fail
    loudly, not silently ship an incomplete package."""
    _patch_dirs(monkeypatch, tmp_path)
    checkpoints = {"teacher_best": _write_fake_checkpoint(tmp_path / "teacher_main_best.pt")}
    export_paths = {
        "teacher": _write_fake_checkpoint(tmp_path / "deploy_teacher.pt"),
        "student": tmp_path / "deploy_student_MISSING.pt",  # deliberately never written
        "lesion_head": _write_fake_checkpoint(tmp_path / "deploy_lesion_head.pt"),
    }
    selection = _fake_selection(tmp_path)

    with pytest.raises(delivery.DeliveryStepFailed):
        delivery.step12_compile_final_zip([], None, checkpoints, export_paths, selection)


def test_step1_refuses_to_proceed_while_the_corrected_training_process_is_live(tmp_path, monkeypatch):
    """Backend-correction directive item 10: "do not execute heavy
    evaluation while active training occupies the CPU" must hold even with
    a (here, deliberately absent) training_summary_corrected.json -- the
    process-liveness check must fire BEFORE the file-existence check."""
    _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(delivery, "_corrected_training_process_is_running", lambda: True)

    with pytest.raises(delivery.DeliveryStepFailed, match="still running"):
        delivery.step1_verify_training_completion(allow_incomplete=False)


def test_step1_dry_run_mode_is_unaffected_by_a_live_training_process(tmp_path, monkeypatch):
    """--dry-run-structure-only must stay usable alongside live training
    (this script's own documented purpose) -- the CPU-contention guard is
    for the real pipeline's heavy steps only."""
    _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(delivery, "_corrected_training_process_is_running", lambda: True)

    result = delivery.step1_verify_training_completion(allow_incomplete=True)
    assert result == {"complete": False, "summary": None}


def test_build_comprehensive_experiment_artifact_assembles_real_sources_not_just_selection_eval(tmp_path, monkeypatch):
    """Backend-correction directive (2026-12-05, item 6): the experiment
    registration step used to register only the small best-vs-last
    selection JSON. This checks the comprehensive artifact actually reads
    the real training-history CSVs, adapter usage ledger, and full
    evaluation summary it claims to assemble -- and never fabricates
    teacher_by_condition when no teacher evaluation has been run."""
    _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(delivery, "FINAL_EXPERIMENT_ARTIFACT_PATH", tmp_path / "artifacts" / "final_experiment_artifact.json")

    (delivery.ARTIFACT_DIR / "student_corrected_training_history.csv").write_text("epoch,loss\n0,1.0\n1,0.5\n")
    (delivery.ARTIFACT_DIR / "teacher_training_history.csv").write_text("epoch,loss\n0,2.0\n")
    (delivery.ARTIFACT_DIR / "adapter_usage_counts_corrected.json").write_text(json.dumps({"usage_counts": {"1": 10, "15": 12}}))
    (delivery.ARTIFACT_DIR / "student_val_results.csv").write_text("patient,condition,NET_dice\nP1,complete,0.7\n")
    full_eval_path = delivery.ARTIFACT_DIR / "evaluation_summary.json"
    full_eval_path.write_text(json.dumps({
        "student_by_condition": {"complete": {"NET_dice_mean": 0.7}},
        "val_patient_ids": ["P1", "P2"],
        "n_val_patients": 2,
        "lesion_checkpoint_path": None,
    }))

    checkpoints = {"teacher_best": _write_fake_checkpoint(tmp_path / "teacher_main_best.pt")}
    export_paths = {
        "teacher": _write_fake_checkpoint(tmp_path / "deploy_teacher.pt"),
        "student": _write_fake_checkpoint(tmp_path / "deploy_student.pt"),
        "lesion_head": _write_fake_checkpoint(tmp_path / "deploy_lesion_head.pt"),
    }
    selection = _fake_selection(tmp_path)
    completion = {"complete": True, "summary": {"epochs_completed": 16}}

    artifact = delivery.build_comprehensive_experiment_artifact(completion, checkpoints, selection, export_paths, full_eval_path)

    assert artifact["corrected_student_training_history"] == [{"epoch": "0", "loss": "1.0"}, {"epoch": "1", "loss": "0.5"}]
    assert artifact["teacher_training_history"] == [{"epoch": "0", "loss": "2.0"}]
    assert artifact["adapter_update_counts"] == {"1": 10, "15": 12}
    assert artifact["per_patient_evaluation_rows"] == [{"patient": "P1", "condition": "complete", "NET_dice": "0.7"}]
    assert artifact["student_by_condition"] == {"complete": {"NET_dice_mean": 0.7}}
    assert artifact["teacher_by_condition"] is None  # never fabricated -- no teacher evaluation was run
    assert artifact["checkpoint_hashes"]["selected_student_training_checkpoint"]["candidate"] == "student_best"
    assert artifact["validation_cohort"]["val_patient_ids"] == ["P1", "P2"]
    assert artifact["training_completion_summary"] == {"epochs_completed": 16}
    assert delivery.FINAL_EXPERIMENT_ARTIFACT_PATH.exists()
    assert json.loads(delivery.FINAL_EXPERIMENT_ARTIFACT_PATH.read_text()) == artifact


def test_build_comprehensive_experiment_artifact_includes_real_teacher_comparison_when_run(tmp_path, monkeypatch):
    """Once a teacher evaluation genuinely ran (step_evaluate_teacher), its real
    teacher_by_condition and the honest teacher-vs-student comparison must be
    included -- not left None as if no teacher evaluation happened."""
    _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(delivery, "FINAL_EXPERIMENT_ARTIFACT_PATH", tmp_path / "artifacts" / "final_experiment_artifact.json")

    full_eval_path = delivery.ARTIFACT_DIR / "evaluation_summary.json"
    full_eval_path.write_text(json.dumps({
        "student_by_condition": {"complete": {"NET_dice_mean": 0.7}},
        "val_patient_ids": ["P1", "P2"], "n_val_patients": 2, "lesion_checkpoint_path": None,
    }))
    teacher_eval_path = delivery.ARTIFACT_DIR / "teacher_evaluation_summary.json"
    teacher_eval_path.write_text(json.dumps({
        "teacher_by_condition": {"complete": {"NET_dice_mean": 0.9}},
        "val_patient_ids": ["P1", "P2"], "n_val_patients": 2,
    }))
    comparison = delivery.build_teacher_vs_student_comparison(full_eval_path, teacher_eval_path)
    assert comparison is not None

    checkpoints = {"teacher_best": _write_fake_checkpoint(tmp_path / "teacher_main_best.pt")}
    export_paths = {
        "teacher": _write_fake_checkpoint(tmp_path / "deploy_teacher.pt"),
        "student": _write_fake_checkpoint(tmp_path / "deploy_student.pt"),
        "lesion_head": _write_fake_checkpoint(tmp_path / "deploy_lesion_head.pt"),
    }
    selection = _fake_selection(tmp_path)
    completion = {"complete": True, "summary": {"epochs_completed": 16}}

    artifact = delivery.build_comprehensive_experiment_artifact(
        completion, checkpoints, selection, export_paths, full_eval_path, teacher_eval_path, comparison,
    )
    assert artifact["teacher_by_condition"] == {"complete": {"NET_dice_mean": 0.9}}
    assert artifact["teacher_vs_student_comparison"]["per_region"]["NET"] == {
        "teacher_dice_mean": 0.9, "student_dice_mean": 0.7, "teacher_minus_student": pytest.approx(0.2),
    }


def test_build_teacher_vs_student_comparison_returns_none_when_either_summary_missing(tmp_path, monkeypatch):
    _patch_dirs(monkeypatch, tmp_path)
    missing = delivery.ARTIFACT_DIR / "does_not_exist.json"
    present = delivery.ARTIFACT_DIR / "evaluation_summary.json"
    present.write_text(json.dumps({"student_by_condition": {}}))
    assert delivery.build_teacher_vs_student_comparison(present, missing) is None
    assert delivery.build_teacher_vs_student_comparison(missing, present) is None


def test_build_teacher_vs_student_comparison_refuses_mismatched_cohorts(tmp_path, monkeypatch):
    """Real correctness requirement (user directive): a comparison is only honest if both
    evaluations covered the IDENTICAL validation patients -- refuse rather than silently
    compare different cohorts and imply they're comparable."""
    _patch_dirs(monkeypatch, tmp_path)
    full_eval_path = delivery.ARTIFACT_DIR / "evaluation_summary.json"
    full_eval_path.write_text(json.dumps({
        "student_by_condition": {"complete": {}}, "val_patient_ids": ["P1", "P2"],
    }))
    teacher_eval_path = delivery.ARTIFACT_DIR / "teacher_evaluation_summary.json"
    teacher_eval_path.write_text(json.dumps({"teacher_by_condition": {"complete": {}}, "val_patient_ids": ["P1", "P3"]}))

    with pytest.raises(delivery.DeliveryStepFailed, match="differ"):
        delivery.build_teacher_vs_student_comparison(full_eval_path, teacher_eval_path)


def test_build_experiment_description_distinguishes_selection_and_final_dice():
    """Manual-acceptance-testing finding (2026-12-05, item 4): the registered
    experiment's description used to report ONLY the small-cohort
    checkpoint-selection Dice, giving no indication that the final
    full-evaluation Dice (on a different, larger cohort) is a distinct
    number. Both values, and both cohort sizes, must appear."""
    selection = {"selected": "student_best", "scores": {"student_best": {"mean_dice": 0.18051421807871926}}}
    comprehensive_artifact = {
        "student_by_condition": {"complete": {"NET_dice_mean": 0.1, "ED_dice_mean": 0.2, "ET_dice_mean": 0.1807}},
        "validation_cohort": {"n_val_patients": 8},
    }
    description = delivery.build_experiment_description(selection, comprehensive_artifact, n_selection_patients=6)
    assert "0.1805" in description
    assert "0.1602" in description  # (0.1 + 0.2 + 0.1807) / 3
    assert "6-patient" in description
    assert "8-patient" in description
    assert "student_best" in description
