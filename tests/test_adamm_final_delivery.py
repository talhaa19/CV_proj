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
