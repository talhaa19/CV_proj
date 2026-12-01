"""Tests for the improved-checkpoint import/registry mechanism (M2-C Task 9):
proves that once a real trained checkpoint is imported, improved/comparative
inference modes switch on automatically with no other code change -- using
a fake-but-structurally-valid checkpoint (a freshly-initialized
build_reference_segresnet()'s own state dict, correct shapes/keys, not real
trained weights), never a real trained model, since none exists yet.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch

TMP_REGISTRY_DIR = Path(tempfile.mkdtemp(prefix="oncoscope_registry_test_"))
os.environ["ONCOSCOPE_IMPROVED_CHECKPOINT_DIR"] = str(TMP_REGISTRY_DIR)

from oncoscope.inference.model_registry import (  # noqa: E402
    IncompatibleCheckpointError,
    import_improved_checkpoint,
    improved_checkpoint_path,
    is_improved_checkpoint_available,
    load_improved_model,
)
from oncoscope.models.baseline.segresnet_reference import build_reference_segresnet  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_registry_dir():
    if improved_checkpoint_path().exists():
        improved_checkpoint_path().unlink()
    meta = improved_checkpoint_path().with_name("metadata.json")
    if meta.exists():
        meta.unlink()
    yield


def _fake_structurally_valid_checkpoint(tmp_path: Path) -> Path:
    """A freshly-initialized model's own state dict: correct architecture,
    correct shapes, NOT trained weights. "Fake-but-structurally-valid",
    per the directive's own phrase for this test."""
    path = tmp_path / "fake_student.pt"
    torch.save(build_reference_segresnet().state_dict(), path)
    return path


def test_not_available_before_any_import():
    assert not is_improved_checkpoint_available()


def test_import_succeeds_and_flips_availability(tmp_path):
    fake_ckpt = _fake_structurally_valid_checkpoint(tmp_path)
    result = import_improved_checkpoint(fake_ckpt, metadata={"seed": 123, "patch_size": 96})
    assert is_improved_checkpoint_available()
    assert result.checkpoint_path == improved_checkpoint_path()
    saved_metadata = json.loads(result.metadata_path.read_text())
    assert saved_metadata["seed"] == 123
    assert saved_metadata["patch_size"] == 96
    assert "imported_at" in saved_metadata


def test_import_rejects_incompatible_state_dict(tmp_path):
    bad_path = tmp_path / "bad.pt"
    torch.save({"not_a_real_key": torch.zeros(3)}, bad_path)
    with pytest.raises((IncompatibleCheckpointError, RuntimeError)):
        import_improved_checkpoint(bad_path)
    assert not is_improved_checkpoint_available()


def test_load_improved_model_raises_clearly_when_none_imported():
    with pytest.raises(FileNotFoundError):
        load_improved_model()


def test_load_improved_model_returns_eval_mode_module(tmp_path):
    fake_ckpt = _fake_structurally_valid_checkpoint(tmp_path)
    import_improved_checkpoint(fake_ckpt)
    model = load_improved_model()
    assert not model.training
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 3, 32, 32, 32)


def test_submit_job_improved_mode_switches_from_failure_to_success_after_import(tmp_path, monkeypatch):
    """The actual end-to-end proof the directive asks for: before import,
    mode='improved' fails with a structured reason; after importing a
    fake-but-structurally-valid checkpoint, the exact same request path
    succeeds -- with no code change in between, only the registry's
    filesystem state changing."""
    import oncoscope.api.main as main_mod

    # isolate this test's DB/storage from other API tests
    db_tmp = tempfile.mkdtemp(prefix="oncoscope_registry_api_test_")
    monkeypatch.setenv("ONCOSCOPE_DB_PATH", str(Path(db_tmp) / "test.db"))
    monkeypatch.setenv("ONCOSCOPE_STORAGE_ROOT", str(Path(db_tmp) / "storage"))
    main_mod.dbmod.init_db()

    from fastapi.testclient import TestClient

    client = TestClient(main_mod.app)
    study_id = client.post("/api/v1/studies", json={"name": "registry switch-on test"}).json()["id"]

    def fake_run_inference(**kwargs):
        from oncoscope.inference.predict import InferenceResult
        import numpy as np

        shape = (4, 4, 4)
        return InferenceResult(
            probabilities=np.ones((3, *shape), dtype="float32"),
            binary_masks=np.ones((3, *shape), dtype="uint8"),
            affine=np.eye(4),
            original_shape=shape,
            present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[],
            latency_seconds=0.01,
            peak_rss_mb=None,
            device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)  # baseline checkpoint presence irrelevant to this test
    # Give the study a fake "uploaded file" row directly so submit_job has something to read.
    session = main_mod.dbmod.get_session()
    job_study = session.get(main_mod.dbmod.Study, study_id)
    job_study.files.append(main_mod.dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    validate_resp = client.post(f"/api/v1/studies/{study_id}/validate")
    assert validate_resp.json()["status"] == "validated", validate_resp.json()

    before = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "improved"})
    assert before.status_code == 200, before.json()
    job_id_before = before.json()["job_id"]
    import time as _time

    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id_before}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "failed"
    assert "no trained improved checkpoint" in status["error_detail"]

    fake_ckpt = _fake_structurally_valid_checkpoint(tmp_path)
    import_improved_checkpoint(fake_ckpt)

    after = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "improved"})
    job_id_after = after.json()["job_id"]
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id_after}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", f"expected success after import, got: {status}"
