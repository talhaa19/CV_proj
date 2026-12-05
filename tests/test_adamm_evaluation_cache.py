"""Backend-correction directive (2026-12-05, "FINAL ADAMM BACKEND INTEGRATION
CLOSURE", item 7): scripts/run_adamm_evaluation.py's resumable CSV cache was
previously keyed ONLY on checkpoint_sha256 -- re-running the same checkpoint
with a different roi_size, base_channels, or lesion-gating setting would
silently reuse stale rows computed under the old configuration. These tests
exercise the cache-keying fix directly (no real model/dataset involved, so
this stays fast and adds no CPU load on top of the live corrected training
run)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_adamm_evaluation as evalmod  # noqa: E402


class _FakeModelConfig:
    def __init__(self, base_channels: int) -> None:
        self.base_channels = base_channels


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_inference_config_key_differs_on_roi_base_channels_and_gating():
    cfg_a = evalmod.inference_config_key(_FakeModelConfig(16), (64, 64, 64), lesion_checkpoint_path=None)
    cfg_b = evalmod.inference_config_key(_FakeModelConfig(16), (96, 96, 96), lesion_checkpoint_path=None)
    cfg_c = evalmod.inference_config_key(_FakeModelConfig(32), (64, 64, 64), lesion_checkpoint_path=None)
    cfg_d = evalmod.inference_config_key(_FakeModelConfig(16), (64, 64, 64), lesion_checkpoint_path=Path("lesion.pt"))
    assert len({cfg_a, cfg_b, cfg_c, cfg_d}) == 4  # every axis of real difference changes the key


def test_load_existing_rows_ignores_a_row_from_a_different_inference_config(tmp_path):
    out_csv = tmp_path / "student_val_results.csv"
    _write_csv(out_csv, [
        {"patient": "P1", "condition": "complete", "checkpoint_sha256": "abc123",
         "inference_config_key": "roi64x64x64_basechannels16_gatingoff", "NET_dice": "0.7"},
    ])
    # Same checkpoint, but a DIFFERENT inference configuration -- must be treated as not cached.
    rows = evalmod._load_existing_rows(out_csv, "abc123", "roi96x96x96_basechannels16_gatingoff")
    assert rows == []


def test_load_existing_rows_accepts_a_row_matching_checkpoint_and_config(tmp_path):
    out_csv = tmp_path / "student_val_results.csv"
    _write_csv(out_csv, [
        {"patient": "P1", "condition": "complete", "checkpoint_sha256": "abc123",
         "inference_config_key": "roi64x64x64_basechannels16_gatingoff", "NET_dice": "0.7"},
    ])
    rows = evalmod._load_existing_rows(out_csv, "abc123", "roi64x64x64_basechannels16_gatingoff")
    assert len(rows) == 1
    assert rows[0]["patient"] == "P1"
    assert rows[0]["NET_dice"] == 0.7  # coerced back to float


def test_load_existing_rows_treats_a_pre_fix_row_with_no_config_key_as_not_cached(tmp_path):
    """A row written before this fix has no inference_config_key column at all -- csv.DictReader
    reports that as None, which must never be treated as a wildcard match for "any configuration"."""
    out_csv = tmp_path / "student_val_results.csv"
    _write_csv(out_csv, [
        {"patient": "P1", "condition": "complete", "checkpoint_sha256": "abc123", "NET_dice": "0.7"},
    ])
    rows = evalmod._load_existing_rows(out_csv, "abc123", "roi64x64x64_basechannels16_gatingoff")
    assert rows == []


# ---------------------------------------------------------------------------
# "URGENT -- FINAL EVALUATION CSV INTEGRITY CORRECTION" (2026-12-05): a real
# CSV ended up with NO header row at all, because evaluate_checkpoint decided
# "a" vs "w" purely from out_csv.exists() -- a pre-existing headerless file
# (or one with an incompatible schema) was silently appended to forever,
# and every later read of it (via csv.DictReader in _load_existing_rows)
# misparsed its first DATA row as the header, permanently defeating
# resumability and producing duplicate rows across every re-run.
# ---------------------------------------------------------------------------

def test_ensure_csv_header_is_safe_to_append_to_allows_a_matching_header(tmp_path):
    out_csv = tmp_path / "out.csv"
    fieldnames = ["a", "b", "c"]
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerow(fieldnames)
        csv.writer(f).writerow([1, 2, 3])
    evalmod._ensure_csv_header_is_safe_to_append_to(out_csv, fieldnames)  # must not raise


def test_ensure_csv_header_is_safe_to_append_to_allows_a_nonexistent_or_empty_file(tmp_path):
    missing = tmp_path / "missing.csv"
    evalmod._ensure_csv_header_is_safe_to_append_to(missing, ["a", "b"])  # does not exist -- fine

    empty = tmp_path / "empty.csv"
    empty.touch()
    evalmod._ensure_csv_header_is_safe_to_append_to(empty, ["a", "b"])  # exists but empty -- fine


def test_ensure_csv_header_is_safe_to_append_to_refuses_a_headerless_file():
    """This is exactly the real corruption found: a file whose first line is DATA, not column
    names (e.g. "0.0,142.0,28335.0,...")."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        out_csv = Path(d) / "headerless.csv"
        with open(out_csv, "w", newline="") as f:
            csv.writer(f).writerow([0.0, 142.0, 28335.0])
        import pytest

        with pytest.raises(RuntimeError, match="missing/incompatible header"):
            evalmod._ensure_csv_header_is_safe_to_append_to(out_csv, ["NET_dice", "ED_dice", "ET_dice"])


def test_ensure_csv_header_is_safe_to_append_to_refuses_an_incompatible_schema():
    import tempfile

    import pytest

    with tempfile.TemporaryDirectory() as d:
        out_csv = Path(d) / "wrong_schema.csv"
        with open(out_csv, "w", newline="") as f:
            csv.writer(f).writerow(["patient", "condition"])  # old/different schema
        with pytest.raises(RuntimeError, match="missing/incompatible header"):
            evalmod._ensure_csv_header_is_safe_to_append_to(out_csv, ["patient", "condition", "checkpoint_sha256"])


def test_evaluate_checkpoint_refuses_to_append_to_a_headerless_file(monkeypatch, tmp_path):
    """End-to-end (within evaluate_checkpoint itself, not just the helper): a headerless
    pre-existing file must stop the real evaluation loop with a clear error on its first
    attempted write, rather than silently appending another headerless/duplicate row."""
    out_csv = tmp_path / "student_val_results.csv"
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerow([0.0, 142.0, 28335.0])  # pre-existing, headerless, real-world shape

    def fake_run_adamm_inference(**kwargs):
        from oncoscope.inference.adamm_predict import AdaMMInferenceResult
        import numpy as np

        mask = np.zeros((3, 4, 4, 4), dtype="uint8")
        return AdaMMInferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
            affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=["T1"],
            missing_modalities=["T1Gd", "T2", "FLAIR"], latency_seconds=0.01, device="cpu",
        )

    def fake_patient_files(patient_dir, pid):
        return {"label": tmp_path / f"{pid}_label.nii.gz", "T1": tmp_path / f"{pid}_T1.nii.gz"}

    def fake_load_ground_truth(label_path):
        import numpy as np

        return np.zeros((3, 4, 4, 4), dtype="uint8")

    monkeypatch.setattr(evalmod, "run_adamm_inference", fake_run_adamm_inference)
    monkeypatch.setattr(evalmod, "patient_files", fake_patient_files)
    monkeypatch.setattr(evalmod, "load_ground_truth", fake_load_ground_truth)
    monkeypatch.setattr(evalmod, "checkpoint_sha256", lambda path: "fakehash")

    import pytest

    with pytest.raises(RuntimeError, match="missing/incompatible header"):
        evalmod.evaluate_checkpoint(
            Path("fake_checkpoint.pt"), None, ["P1"], _FakeModelConfig(16), [[True, False, False, False]], out_csv,
        )


# ---------------------------------------------------------------------------
# Teacher-vs-student comparison (2026-12-05): evaluate_teacher_checkpoint is
# the teacher-branch counterpart to evaluate_checkpoint, added for the
# required "compare teacher and student on identical complete-modality
# validation cases" directive. Same resumability/header-safety discipline,
# exercised directly here with a mocked teacher-inference call (no real
# model/dataset involved).
# ---------------------------------------------------------------------------

def _fake_teacher_inference_result():
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult
    import numpy as np

    mask = np.zeros((3, 4, 4, 4), dtype="uint8")
    return AdaMMInferenceResult(
        probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
        affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=["T1", "T1Gd", "T2", "FLAIR"],
        missing_modalities=[], latency_seconds=0.02, device="cpu",
    )


def test_evaluate_teacher_checkpoint_writes_complete_condition_rows_only(monkeypatch, tmp_path):
    out_csv = tmp_path / "teacher_val_results.csv"

    def fake_run_adamm_teacher_inference(**kwargs):
        return _fake_teacher_inference_result()

    def fake_patient_files(patient_dir, pid):
        return {"label": tmp_path / f"{pid}_label.nii.gz", "T1": tmp_path / f"{pid}_T1.nii.gz",
                "T1Gd": tmp_path / f"{pid}_T1Gd.nii.gz", "T2": tmp_path / f"{pid}_T2.nii.gz", "FLAIR": tmp_path / f"{pid}_FLAIR.nii.gz"}

    def fake_load_ground_truth(label_path):
        import numpy as np
        return np.zeros((3, 4, 4, 4), dtype="uint8")

    monkeypatch.setattr(evalmod, "run_adamm_teacher_inference", fake_run_adamm_teacher_inference)
    monkeypatch.setattr(evalmod, "patient_files", fake_patient_files)
    monkeypatch.setattr(evalmod, "load_ground_truth", fake_load_ground_truth)
    monkeypatch.setattr(evalmod, "checkpoint_sha256", lambda path: "teacherhash")

    rows = evalmod.evaluate_teacher_checkpoint(Path("fake_teacher.pt"), ["P1", "P2"], _FakeModelConfig(16), out_csv)
    assert len(rows) == 2
    assert {r["patient"] for r in rows} == {"P1", "P2"}
    assert all(r["condition"] == "complete" for r in rows)


def test_evaluate_teacher_checkpoint_resumes_already_completed_patients(monkeypatch, tmp_path):
    out_csv = tmp_path / "teacher_val_results.csv"
    calls = []

    def fake_run_adamm_teacher_inference(**kwargs):
        calls.append(kwargs)
        return _fake_teacher_inference_result()

    def fake_patient_files(patient_dir, pid):
        return {"label": tmp_path / f"{pid}_label.nii.gz", "T1": tmp_path / f"{pid}_T1.nii.gz",
                "T1Gd": tmp_path / f"{pid}_T1Gd.nii.gz", "T2": tmp_path / f"{pid}_T2.nii.gz", "FLAIR": tmp_path / f"{pid}_FLAIR.nii.gz"}

    def fake_load_ground_truth(label_path):
        import numpy as np
        return np.zeros((3, 4, 4, 4), dtype="uint8")

    monkeypatch.setattr(evalmod, "run_adamm_teacher_inference", fake_run_adamm_teacher_inference)
    monkeypatch.setattr(evalmod, "patient_files", fake_patient_files)
    monkeypatch.setattr(evalmod, "load_ground_truth", fake_load_ground_truth)
    monkeypatch.setattr(evalmod, "checkpoint_sha256", lambda path: "teacherhash")

    evalmod.evaluate_teacher_checkpoint(Path("fake_teacher.pt"), ["P1"], _FakeModelConfig(16), out_csv)
    assert len(calls) == 1
    rows = evalmod.evaluate_teacher_checkpoint(Path("fake_teacher.pt"), ["P1", "P2"], _FakeModelConfig(16), out_csv)
    assert len(calls) == 2  # only P2 re-ran; P1 was skipped as already-done
    assert {r["patient"] for r in rows} == {"P1", "P2"}
