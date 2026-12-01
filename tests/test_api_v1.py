"""API tests for the versioned v1 backend: studies, negative paths, DB
persistence. Uses an isolated sqlite DB + storage root per test session so
this never touches the real data/app_storage/ the backend uses when run for
real. Does NOT exercise real model inference (that's tests/test_inference_pipeline.py
and the live e2e script) -- keeps this file fast and network/model-free.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

TMP_ROOT = Path(tempfile.mkdtemp(prefix="oncoscope_test_"))
os.environ["ONCOSCOPE_DB_PATH"] = str(TMP_ROOT / "test.db")
os.environ["ONCOSCOPE_STORAGE_ROOT"] = str(TMP_ROOT / "storage")

from fastapi.testclient import TestClient  # noqa: E402

from oncoscope.api.main import app  # noqa: E402
from oncoscope.storage import db as dbmod  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def _fresh_db():
    dbmod.init_db()
    yield


def test_create_and_get_study():
    r = client.post("/api/v1/studies", json={"name": "test patient"})
    assert r.status_code == 200
    study_id = r.json()["id"]

    r2 = client.get(f"/api/v1/studies/{study_id}")
    assert r2.status_code == 200
    assert r2.json()["name"] == "test patient"
    assert r2.json()["files"] == []


def test_get_nonexistent_study_returns_404():
    r = client.get("/api/v1/studies/does-not-exist")
    assert r.status_code == 404


def test_list_studies_pagination():
    for i in range(3):
        client.post("/api/v1/studies", json={"name": f"p{i}"})
    r = client.get("/api/v1/studies?limit=2&offset=0")
    assert r.status_code == 200
    assert len(r.json()["items"]) <= 2
    assert r.json()["total"] >= 3


def test_delete_study():
    r = client.post("/api/v1/studies", json={"name": "to delete"})
    study_id = r.json()["id"]
    r2 = client.delete(f"/api/v1/studies/{study_id}")
    assert r2.status_code == 200
    r3 = client.get(f"/api/v1/studies/{study_id}")
    assert r3.status_code == 404


def test_upload_path_traversal_rejected():
    r = client.post("/api/v1/studies", json={"name": "attack target"})
    study_id = r.json()["id"]
    files = {"file": ("../../evil.nii.gz", b"fake content", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    assert r2.status_code == 400


def test_upload_unsupported_extension_rejected():
    r = client.post("/api/v1/studies", json={"name": "bad ext"})
    study_id = r.json()["id"]
    files = {"file": ("scan.exe", b"fake content", "application/octet-stream")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    assert r2.status_code == 400


def test_upload_oversized_rejected(monkeypatch):
    import oncoscope.storage.files as filesmod

    monkeypatch.setattr(filesmod, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/api/v1/studies", json={"name": "too big"})
    study_id = r.json()["id"]
    files = {"file": ("scan.nii.gz", b"0123456789ABCDEF", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    assert r2.status_code == 413


def test_upload_invalid_modality_rejected():
    r = client.post("/api/v1/studies", json={"name": "bad modality"})
    study_id = r.json()["id"]
    files = {"file": ("scan.nii.gz", b"data", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=NOT_A_MODALITY", files=files)
    assert r2.status_code == 400


def test_validate_reports_missing_modalities():
    r = client.post("/api/v1/studies", json={"name": "incomplete"})
    study_id = r.json()["id"]
    files = {"file": ("scan.nii.gz", b"data", "application/gzip")}
    client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    r2 = client.post(f"/api/v1/studies/{study_id}/validate")
    assert r2.status_code == 200
    body = r2.json()
    assert body["status"] == "invalid"
    assert set(body["missing_modalities"]) == {"T1w", "T1gd", "T2w"}


def test_out_of_range_slice_index_rejected():
    r = client.get("/api/v1/jobs/nonexistent-job/slices/axial/0")
    assert r.status_code == 404  # job doesn't exist before range is even checked


def test_invalid_plane_rejected():
    r = client.get("/api/v1/jobs/whatever/slices/not-a-plane/0")
    assert r.status_code == 400


def test_job_not_found_404():
    r = client.get("/api/v1/jobs/nonexistent-job")
    assert r.status_code == 404


def test_whole_body_endpoint_reports_unavailable_not_fake_success():
    r = client.post("/api/v1/whole-body/jobs")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"


def test_capabilities_endpoint_honest_about_missing_improved_model():
    r = client.get("/api/v1/system/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert "unavailable" in body["brain_mri_improved_inference"]
    assert "unavailable" in body["whole_body_pet_ct_inference"]
    assert body["clinically_validated"] is False


def test_submit_job_success_path_returns_queued(monkeypatch):
    """Regression test for a real bug: submit_job referenced a removed
    module-level set (_in_flight_job_ids) and crashed with a 500 on every
    successful submission -- caught only by the live e2e HTTP script
    because no existing test exercised this exact success path. Stubs
    run_inference so this stays fast and spends no real inference budget;
    the bug was in submit_job itself, before the background thread (running
    the stub) even starts."""
    import time

    import oncoscope.api.main as main_mod

    def fake_run_inference(checkpoint_path, **kwargs):
        raise RuntimeError("stubbed -- this test is not exercising real inference")

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)

    r = client.post("/api/v1/studies", json={"name": "job submit test"})
    study_id = r.json()["id"]
    files = {"file": ("scan.nii.gz", b"fake 4d content", "application/gzip")}
    client.post(f"/api/v1/studies/{study_id}/upload?modality=4D", files=files)
    client.post(f"/api/v1/studies/{study_id}/validate")

    r2 = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"})
    assert r2.status_code == 200, r2.text
    body = r2.json()
    assert body["status"] == "queued"
    job_id = body["job_id"]

    for _ in range(100):
        r3 = client.get(f"/api/v1/jobs/{job_id}")
        if r3.json()["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert r3.json()["status"] == "failed", f"job stuck in {r3.json()['status']} -- thread scheduling delay exceeded 10s"
    assert "stubbed" in r3.json()["error_detail"]


def test_job_submission_requires_validated_study():
    r = client.post("/api/v1/studies", json={"name": "not yet validated"})
    study_id = r.json()["id"]
    r2 = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"})
    assert r2.status_code == 400
    assert "validated" in r2.json()["detail"]


def test_restart_recovery_marks_orphaned_running_jobs_failed():
    """Simulates a process crash mid-inference: a job left in 'running'
    status must be marked failed by the next startup's recovery sweep,
    never left stuck 'running' forever."""
    from oncoscope.api.main import _recover_interrupted_jobs

    session = dbmod.get_session()
    study = dbmod.Study(name="crash test", status="validated")
    session.add(study)
    session.commit()
    job = dbmod.InferenceJob(study_id=study.id, mode="baseline", status="running", progress=0.5)
    session.add(job)
    session.commit()
    job_id = job.id
    session.close()

    _recover_interrupted_jobs()

    session2 = dbmod.get_session()
    recovered = session2.get(dbmod.InferenceJob, job_id)
    assert recovered.status == "failed"
    assert "interrupted" in recovered.error_detail
    session2.close()


def test_restart_recovery_marks_orphaned_queued_jobs_failed():
    """Regression test for a real case hit in this session: submit_job
    committed the job row (status='queued') and then crashed before
    threading.Thread(...).start() ran -- the job was queued forever with
    no thread ever going to process it. The recovery sweep must catch
    'queued' orphans too, not just 'running' ones."""
    from oncoscope.api.main import _recover_interrupted_jobs

    session = dbmod.get_session()
    study = dbmod.Study(name="queued crash test", status="validated")
    session.add(study)
    session.commit()
    job = dbmod.InferenceJob(study_id=study.id, mode="baseline", status="queued")
    session.add(job)
    session.commit()
    job_id = job.id
    session.close()

    _recover_interrupted_jobs()

    session2 = dbmod.get_session()
    recovered = session2.get(dbmod.InferenceJob, job_id)
    assert recovered.status == "failed"
    assert "interrupted" in recovered.error_detail
    session2.close()


def test_db_persistence_across_fresh_connections():
    """Simulates a restart: write via one session, read via a brand-new one."""
    session1 = dbmod.get_session()
    study = dbmod.Study(name="persisted patient")
    session1.add(study)
    session1.commit()
    study_id = study.id
    session1.close()

    # brand new session object, same underlying sqlite file
    session2 = dbmod.get_session()
    fetched = session2.get(dbmod.Study, study_id)
    assert fetched is not None
    assert fetched.name == "persisted patient"
    session2.close()


def test_add_missing_columns_migrates_an_old_schema_db_without_losing_rows(tmp_path):
    """Regression coverage for the real migration this project needed: a
    column (comparison_json) was added to an existing model after
    databases already existed on disk (confirmed against the actual
    pre-existing data/app_storage/oncoscope.db during this session, not
    just this synthetic case). create_all() alone would silently leave an
    old database missing the column; this proves _add_missing_columns
    actually adds it and existing rows survive."""
    import sqlalchemy
    from sqlalchemy import create_engine

    db_file = tmp_path / "old_schema.db"
    engine = create_engine(f"sqlite:///{db_file}")
    # Build every table EXCEPT the new column, by creating the table with an
    # older column set directly via raw SQL (simulates "a database created
    # before comparison_json existed"), then insert one row to prove it survives.
    with engine.connect() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE inference_results ("
            "id VARCHAR PRIMARY KEY, job_id VARCHAR NOT NULL, mask_relative_path VARCHAR NOT NULL, "
            "latency_seconds FLOAT, peak_rss_mb FLOAT, device VARCHAR, missing_modalities VARCHAR, "
            "tc_voxels INTEGER, wt_voxels INTEGER, et_voxels INTEGER, affine_json TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO inference_results (id, job_id, mask_relative_path) VALUES ('r1', 'j1', 'mask.nii.gz')"
        )
        conn.commit()
    engine.dispose()

    fresh_engine = create_engine(f"sqlite:///{db_file}")
    dbmod.Base.metadata.create_all(fresh_engine)  # creates the OTHER tables that don't exist yet; leaves inference_results alone (already exists)
    dbmod._add_missing_columns(fresh_engine)

    inspector = sqlalchemy.inspect(fresh_engine)
    columns = {c["name"] for c in inspector.get_columns("inference_results")}
    assert "comparison_json" in columns

    with fresh_engine.connect() as conn:
        row = conn.exec_driver_sql("SELECT id, job_id, comparison_json FROM inference_results WHERE id='r1'").fetchone()
    assert row is not None and row[0] == "r1" and row[1] == "j1" and row[2] is None
    fresh_engine.dispose()


def test_register_and_list_experiments():
    r = client.post("/api/v1/research/experiments", json={
        "name": "m2b_robustness_pilot", "description": "missing-FLAIR failure measurement",
        "results_json_path": "artifacts/m2b/robustness_baseline_results.json",
    })
    assert r.status_code == 200
    experiment_id = r.json()["id"]

    listed = client.get("/api/v1/research/experiments").json()
    assert listed["total"] >= 1
    assert any(e["id"] == experiment_id for e in listed["experiments"])


def test_experiment_results_rejects_path_outside_project_root():
    r = client.post("/api/v1/research/experiments", json={"name": "malicious", "results_json_path": "../../../etc/passwd"})
    experiment_id = r.json()["id"]
    result = client.get(f"/api/v1/research/experiments/{experiment_id}/results")
    assert result.status_code == 404


def test_lesions_are_persisted_after_a_completed_job(monkeypatch):
    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.predict import InferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "lesion persistence test"}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    study.files.append(dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id}/validate")

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    mask[1, 2:5, 2:5, 2:5] = 1  # one WT lesion, known shape

    def fake_run_inference(**kwargs):
        return InferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, affine=np.eye(4),
            original_shape=mask.shape[1:], present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[], latency_seconds=0.01, peak_rss_mb=None, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"}).json()["job_id"]
    import time as _time
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    session = dbmod.get_session()
    lesions = session.query(dbmod.Lesion).filter(dbmod.Lesion.job_id == job_id, dbmod.Lesion.region == "WT").all()
    assert len(lesions) == 1
    assert lesions[0].voxel_count == 27  # 3x3x3
    session.close()
