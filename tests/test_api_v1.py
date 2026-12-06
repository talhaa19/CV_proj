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


def _register_real_adamm_study_files(study_id: str, modalities=("T1", "T1Gd", "T2", "FLAIR")) -> None:
    """Backend-correction directive (2026-12-05, item 1): validate_study's
    AdaMM path now actually opens and geometry-checks each present modality
    file (oncoscope.inference.predict._load_separate_modalities), instead of
    only checking the DB's modality names -- so a StudyFile row pointing at a
    path that was never written to disk (this file's previous
    `fake_X.nii.gz` placeholder pattern) is now correctly rejected as a
    malformed/missing file rather than silently accepted. Writes genuine
    minimal NIfTI files (shared affine, small shape) so these tests exercise
    behavior past validation, same as a real upload would."""
    import nibabel as nib
    import numpy as np

    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    affine = np.eye(4)
    data = np.zeros((8, 8, 8), dtype=np.float32)
    for modality in modalities:
        rel_path = f"{study_id}/{modality}_real.nii.gz"
        abs_path = dbmod.storage_root() / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(data, affine), str(abs_path))
        study.files.append(dbmod.StudyFile(modality=modality, relative_path=rel_path))
    session.commit()
    session.close()


def test_api_key_disabled_by_default():
    """Deployment-configuration finding (2026-12-05, item 7): with no
    ONCOSCOPE_API_KEY set (the default, and every other test in this
    file's environment), no endpoint should require an API key -- this is
    the opt-in access control, not an always-on one."""
    r = client.get("/api/v1/studies")
    assert r.status_code == 200


def test_api_key_enforced_when_configured(monkeypatch):
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_API_KEY", "secret-test-key")
    assert client.get("/api/v1/studies").status_code == 401
    assert client.get("/api/v1/studies", headers={"x-api-key": "wrong"}).status_code == 401
    assert client.get("/api/v1/studies", headers={"x-api-key": "secret-test-key"}).status_code == 200
    # health checks must stay reachable even with an API key configured (load balancers/liveness probes)
    assert client.get("/health").status_code == 200


VERCEL_ORIGIN = "https://cv-proj-flame.vercel.app"


def _preflight(path, method, origin=VERCEL_ORIGIN, requested_headers="content-type,x-api-key"):
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": requested_headers,
        },
    )


def test_cors_preflight_is_answered_before_the_api_key_check(monkeypatch):
    """Live blocker (2026-12-06): the key check ran outside CORSMiddleware, so
    every browser preflight from the Vercel frontend got a bare 401 with no
    CORS headers. Preflights carry header names, never the key itself."""
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_API_KEY", "secret-test-key")
    for path, method in [
        ("/api/v1/system/capabilities", "GET"),
        ("/api/v1/studies", "POST"),
        ("/api/v1/studies/any-study/upload?modality=T1Gd", "POST"),
        ("/api/v1/studies/any-study", "DELETE"),
    ]:
        r = _preflight(path, method)
        assert r.status_code == 200, (path, method, r.text)
        assert r.headers["access-control-allow-origin"] == VERCEL_ORIGIN
        assert method in r.headers["access-control-allow-methods"]
        allowed = {h.strip().lower() for h in r.headers["access-control-allow-headers"].split(",")}
        assert {"x-api-key", "content-type"} <= allowed
        assert "Origin" in r.headers["vary"]


def test_cors_keeps_protected_requests_behind_the_key_and_401s_readable(monkeypatch):
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_API_KEY", "secret-test-key")
    origin = {"Origin": VERCEL_ORIGIN}
    missing = client.get("/api/v1/studies", headers=origin)
    assert missing.status_code == 401
    # The 401 carries CORS headers, so the browser lets the frontend read it.
    assert missing.headers["access-control-allow-origin"] == VERCEL_ORIGIN
    assert missing.json()["detail"] == "missing or invalid X-API-Key header"
    assert client.get("/api/v1/studies", headers={**origin, "X-API-Key": "wrong"}).status_code == 401
    ok = client.get("/api/v1/studies", headers={**origin, "X-API-Key": "secret-test-key"})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == VERCEL_ORIGIN
    assert "X-File-Sha256" in ok.headers["access-control-expose-headers"]
    # An OPTIONS request without preflight headers is an ordinary request.
    assert client.options("/api/v1/studies").status_code == 401
    assert client.options("/api/v1/studies", headers=origin).status_code == 401


def test_cors_rejects_origins_methods_and_headers_outside_the_allowlist(monkeypatch):
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_API_KEY", "secret-test-key")
    lookalike = _preflight("/api/v1/studies", "POST", origin="https://cv-proj-flame-copy.vercel.app")
    assert lookalike.status_code == 400
    assert "access-control-allow-origin" not in lookalike.headers
    assert _preflight("/api/v1/studies", "PUT").status_code == 400
    assert _preflight("/api/v1/studies", "GET", requested_headers="x-api-key,x-other").status_code == 400
    foreign = client.get("/api/v1/studies", headers={"Origin": "https://example.org", "X-API-Key": "secret-test-key"})
    assert "access-control-allow-origin" not in foreign.headers


def test_cors_origin_configuration():
    from oncoscope.api.main import _parse_cors_origins

    defaults = set(_parse_cors_origins(None))
    assert {
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:4173", "http://127.0.0.1:4173",
        VERCEL_ORIGIN,
    } <= defaults
    assert not any(o.endswith("/") or "*" in o for o in defaults)
    # The environment variable replaces the defaults; trailing slashes would never match.
    assert _parse_cors_origins(f" {VERCEL_ORIGIN}/ , http://localhost:5173 ") == [VERCEL_ORIGIN, "http://localhost:5173"]
    with pytest.raises(ValueError):
        _parse_cors_origins("http://localhost:5173,*")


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


def test_upload_aborts_during_read_before_buffering_the_whole_file(monkeypatch):
    """Audit-correction (M2-C, confirmed finding #10): the upload endpoint
    used to `await file.read()` the entire body unconditionally and only
    check the size limit afterward (inside save_upload) -- a large/hostile
    upload had to be fully buffered into memory before the 413 was ever
    raised. This patches the API module's OWN imported MAX_UPLOAD_BYTES
    (not oncoscope.storage.files', which test_upload_oversized_rejected
    above already covers via save_upload's independent check) to prove
    _read_upload_bounded's early-abort-during-read path is the one
    actually catching it, not just the fallback inside save_upload."""
    import oncoscope.api.main as mainmod

    monkeypatch.setattr(mainmod, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/api/v1/studies", json={"name": "too big, caught during read"})
    study_id = r.json()["id"]
    files = {"file": ("scan.nii.gz", b"0123456789ABCDEF" * 100, "application/gzip")}  # 1600 bytes >> patched limit of 10
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    assert r2.status_code == 413
    assert "before buffering the rest" in r2.json()["detail"]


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
    assert body["resolved_pipeline"] == "legacy"


def test_upload_accepts_adamm_modality_names():
    """Real bug found and fixed (2026-12-05): this endpoint's modality
    whitelist previously only recognized the legacy MSD names, so an
    AdaMM-named upload (T1, T1Gd, T2) was rejected with a 400 before
    /validate's own already-fixed dual-convention check ever ran."""
    r = client.post("/api/v1/studies", json={"name": "adamm upload"})
    study_id = r.json()["id"]
    for modality in ("T1", "T1Gd", "T2"):
        files = {"file": (f"scan_{modality}.nii.gz", b"data", "application/gzip")}
        r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality={modality}", files=files)
        assert r2.status_code == 200, r2.json()


def test_upload_rejects_contradictory_brats_filename_modality():
    """Manual-acceptance-testing finding (2026-12-05): a file recognizably
    named with the BraTS-MET post-contrast suffix ("t1c" -> T1Gd) but
    declared as plain "T1" must be rejected -- previously nothing checked
    the filename against the declared modality at all, so a mislabeled
    upload would silently corrupt the study's modality assignment."""
    r = client.post("/api/v1/studies", json={"name": "contradictory filename"})
    study_id = r.json()["id"]
    files = {"file": ("BraTS-MET-00090-000-t1c.nii.gz", b"data", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=T1", files=files)
    assert r2.status_code == 400
    assert "T1Gd" in r2.json()["detail"]


def test_upload_rejects_contradictory_brats_filename_modality_against_legacy_name():
    """Same contradiction, but declared with the legacy MSD name (T1w) for
    the same underlying modality -- the check must normalize both
    conventions before comparing, not just compare literal strings."""
    r = client.post("/api/v1/studies", json={"name": "contradictory filename, legacy name"})
    study_id = r.json()["id"]
    files = {"file": ("BraTS-MET-00090-000-t1c.nii.gz", b"data", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=T1w", files=files)
    assert r2.status_code == 400
    assert "T1Gd" in r2.json()["detail"]


def test_upload_accepts_consistent_brats_filename_modality():
    r = client.post("/api/v1/studies", json={"name": "consistent filename"})
    study_id = r.json()["id"]
    files = {"file": ("BraTS-MET-00090-000-t1c.nii.gz", b"data", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=T1Gd", files=files)
    assert r2.status_code == 200, r2.json()


def test_upload_accepts_filename_with_no_recognizable_brats_token():
    r = client.post("/api/v1/studies", json={"name": "no brats token in filename"})
    study_id = r.json()["id"]
    files = {"file": ("patient_scan_001.nii.gz", b"data", "application/gzip")}
    r2 = client.post(f"/api/v1/studies/{study_id}/upload?modality=T1", files=files)
    assert r2.status_code == 200, r2.json()


def test_readiness_true_when_adamm_available_even_without_legacy_checkpoint(monkeypatch):
    """Manual-acceptance-testing finding (2026-12-05, item 5): overall
    /api/v1/system/ready must not depend on the legacy MSD checkpoint --
    AdaMM (the primary methodology) being available is sufficient on its
    own."""
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: False)
    monkeypatch.setattr(main_mod, "_adamm_model_readiness", lambda: {"state": "evaluated", "detail": "ok"})
    r = client.get("/api/v1/system/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["checks"]["adamm_model"] is True
    assert body["checks"]["checkpoint"] is False


def test_readiness_false_when_neither_adamm_nor_legacy_available(monkeypatch):
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: False)
    monkeypatch.setattr(main_mod, "_adamm_model_readiness", lambda: {"state": "unavailable", "detail": "no checkpoint"})
    r = client.get("/api/v1/system/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is False


def test_create_study_rejects_invalid_pipeline():
    r = client.post("/api/v1/studies", json={"name": "bad pipeline", "pipeline": "not_a_real_pipeline"})
    assert r.status_code == 400


def test_explicit_adamm_pipeline_resolves_the_flair_only_ambiguity():
    """Directive follow-up (2026-12-05, 'PREPARE FINAL DELIVERY'): a study
    with only "FLAIR" uploaded used to always tie between the two naming
    conventions and default to legacy (test_validate_reports_missing_modalities
    above) -- an explicit `pipeline="adamm"` at study creation now resolves
    that ambiguity directly instead of relying on the tie-break heuristic."""
    r = client.post("/api/v1/studies", json={"name": "explicit adamm", "pipeline": "adamm"})
    study_id = r.json()["id"]
    assert r.json()["pipeline"] == "adamm"
    files = {"file": ("scan.nii.gz", b"data", "application/gzip")}
    client.post(f"/api/v1/studies/{study_id}/upload?modality=FLAIR", files=files)
    r2 = client.post(f"/api/v1/studies/{study_id}/validate")
    body = r2.json()
    assert body["resolved_pipeline"] == "adamm"
    assert set(body["missing_modalities"]) == {"T1", "T1Gd", "T2"}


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


def test_experiment_results_with_nan_values_returns_200_with_null_not_a_500():
    """URGENT -- FINAL EVALUATION CSV INTEGRITY CORRECTION (2026-12-05), item 12: confirmed
    Starlette's JSONResponse.render() calls json.dumps(..., allow_nan=False), so an endpoint
    returning a dict containing a real NaN/Infinity float previously crashed the request with
    a 500 ValueError instead of responding at all. Real evaluation artifacts genuinely contain
    NaN (e.g. aggregate_metric_rows' *_std keys when a condition has only one sample). This
    reproduces that exact shape end-to-end through the real registered-experiment endpoint.
    Writes its fixture inside the project root (not tmp_path) because the endpoint under test
    rejects any results_json_path that resolves outside PROJECT_ROOT."""
    import json as _json
    from oncoscope.api.main import PROJECT_ROOT

    results_path = PROJECT_ROOT / "artifacts" / "m2b" / "_test_nan_regression_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(_json.dumps({
        "NET_dice_mean": 0.5, "NET_dice_std": float("nan"), "latency_overflow": float("inf"),
    }))
    try:
        relative_path = results_path.relative_to(PROJECT_ROOT)
        r = client.post("/api/v1/research/experiments", json={
            "name": "nan_regression", "results_json_path": str(relative_path),
        })
        experiment_id = r.json()["id"]

        result = client.get(f"/api/v1/research/experiments/{experiment_id}/results")
        assert result.status_code == 200
        body = result.json()
        assert body["results"]["NET_dice_mean"] == 0.5
        assert body["results"]["NET_dice_std"] is None  # NaN sanitized to JSON null, not dropped or crashed on
        assert body["results"]["latency_overflow"] is None  # Infinity sanitized the same way
    finally:
        results_path.unlink(missing_ok=True)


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


def test_comparative_job_persists_both_baseline_and_improved_masks(monkeypatch):
    """Audit-correction (M2-C, confirmed finding #11): a comparative job
    previously ran real baseline inference but discarded its mask (only a
    voxel-count summary survived in comparison_json) -- the frontend would
    have had to rerun baseline inference itself just to show a side-by-
    side view. Stubs run_inference to return two DISTINGUISHABLE fake
    masks (different lesion shapes) depending on whether it's called with
    checkpoint_path= (baseline) or model= (improved), then confirms both
    are independently retrievable via the new variant= parameter on
    measurements/slices/mesh, not just one of them."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.predict import InferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "comparative persistence test"}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    study.files.append(dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id}/validate")

    baseline_mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    baseline_mask[1, 0:2, 0:2, 0:2] = 1  # WT: one small lesion, 8 voxels
    improved_mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    improved_mask[1, 2:6, 2:6, 2:6] = 1  # WT: one larger, differently-positioned lesion, 64 voxels

    def fake_run_inference(**kwargs):
        mask = baseline_mask if "checkpoint_path" in kwargs else improved_mask
        return InferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, affine=np.eye(4),
            original_shape=mask.shape[1:], present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[], latency_seconds=0.01, peak_rss_mb=None, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)
    monkeypatch.setattr(main_mod, "is_improved_checkpoint_available", lambda: True)
    monkeypatch.setattr(main_mod, "load_improved_model", lambda: object())

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "comparative"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    session = dbmod.get_session()
    row = session.query(dbmod.InferenceResultRow).filter(dbmod.InferenceResultRow.job_id == job_id).one()
    assert row.baseline_mask_relative_path is not None
    assert row.baseline_mask_relative_path != row.mask_relative_path
    session.close()

    measurements_improved = client.get(f"/api/v1/jobs/{job_id}/measurements").json()
    measurements_baseline = client.get(f"/api/v1/jobs/{job_id}/measurements?variant=baseline").json()
    assert measurements_improved["WT"]["lesions"][0]["voxel_count"] == 64
    assert measurements_baseline["WT"]["lesions"][0]["voxel_count"] == 8
    assert measurements_improved["variant"] == "improved"
    assert measurements_baseline["variant"] == "baseline"

    mesh_improved = client.get(f"/api/v1/jobs/{job_id}/mesh/WT")
    mesh_baseline = client.get(f"/api/v1/jobs/{job_id}/mesh/WT?variant=baseline")
    assert mesh_improved.status_code == 200 and mesh_baseline.status_code == 200

    slice_baseline = client.get(f"/api/v1/jobs/{job_id}/slices/axial/4?variant=baseline").json()
    assert slice_baseline["variant"] == "baseline"


def test_variant_query_param_rejects_unknown_value():
    r = client.post("/api/v1/studies", json={"name": "bad variant"})
    study_id = r.json()["id"]
    r2 = client.get(f"/api/v1/jobs/{study_id}/measurements?variant=not_a_real_variant")
    assert r2.status_code == 400


def test_baseline_variant_404s_for_a_non_comparative_job(monkeypatch):
    """A baseline-mode (or improved-mode) job never populates
    baseline_mask_relative_path -- requesting variant=baseline on one must
    404, not silently fall back to the improved/baseline mask it does have
    (that would quietly show the wrong data as if it were the other arm)."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.predict import InferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "non-comparative variant test"}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    study.files.append(dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id}/validate")

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    mask[1, 2:5, 2:5, 2:5] = 1

    def fake_run_inference(**kwargs):
        return InferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, affine=np.eye(4),
            original_shape=mask.shape[1:], present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[], latency_seconds=0.01, peak_rss_mb=None, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    r = client.get(f"/api/v1/jobs/{job_id}/measurements?variant=baseline")
    assert r.status_code == 404


def _complete_baseline_job_with_mesh(monkeypatch, name: str):
    """Shared setup for the mesh caching/concurrency tests below: a
    completed baseline-mode job with a mask large enough to have a real
    surface to mesh."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.predict import InferenceResult

    study_id = client.post("/api/v1/studies", json={"name": name}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    study.files.append(dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id}/validate")

    mask = np.zeros((3, 16, 16, 16), dtype="uint8")
    mask[1, 4:12, 4:12, 4:12] = 1

    def fake_run_inference(**kwargs):
        return InferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, affine=np.eye(4),
            original_shape=mask.shape[1:], present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[], latency_seconds=0.01, peak_rss_mb=None, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status
    return job_id


def test_mesh_repeated_requests_serve_cached_file_without_recomputing(monkeypatch):
    """Manual-acceptance-testing finding (2026-12-05, item 3/6): reopening
    a job's mesh used to call extract_mesh/write_glb on every single
    request. A second request for the same (job, region, variant) must
    reuse the cached .glb instead of recomputing it."""
    import oncoscope.api.main as main_mod

    job_id = _complete_baseline_job_with_mesh(monkeypatch, "mesh cache test")

    calls = {"n": 0}
    real_extract_mesh = main_mod.extract_mesh

    def counting_extract_mesh(*args, **kwargs):
        calls["n"] += 1
        return real_extract_mesh(*args, **kwargs)

    monkeypatch.setattr(main_mod, "extract_mesh", counting_extract_mesh)

    r1 = client.get(f"/api/v1/jobs/{job_id}/mesh/WT")
    r2 = client.get(f"/api/v1/jobs/{job_id}/mesh/WT")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.content == r2.content
    assert calls["n"] == 1, "second request should have served the cached .glb, not recomputed it"


def test_mesh_concurrent_requests_do_not_corrupt_or_500(monkeypatch):
    """Manual-acceptance-testing finding (2026-12-05, item 3): before the
    cache-check + atomic-rename fix, concurrent first-time requests for the
    same (job, region, variant) raced on the same output path -- one
    thread's truncating write could be served (or interrupted) mid-write
    to another thread's response. Fires several genuinely concurrent
    requests at a freshly-completed job's mesh endpoint and requires every
    one to come back 200 with byte-identical, valid glb content."""
    from concurrent.futures import ThreadPoolExecutor

    job_id = _complete_baseline_job_with_mesh(monkeypatch, "mesh concurrency test")

    def fetch():
        return client.get(f"/api/v1/jobs/{job_id}/mesh/WT")

    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: fetch(), range(8)))

    for r in responses:
        assert r.status_code == 200, r.text
        assert r.content[:4] == b"glTF"
    assert len({r.content for r in responses}) == 1, "all concurrent responses must be byte-identical"


def test_deleting_a_study_removes_its_cached_meshes(monkeypatch):
    """Portable demo (2026-12-06): meshes are cached in storage/meshes, outside
    the study folder that delete_study removes, so they used to outlive their
    study. With the demo's storage cap that matters: deleting a study has to
    free its space, and its meshes must not stay downloadable."""
    job_id = _complete_baseline_job_with_mesh(monkeypatch, "mesh delete test")
    assert client.get(f"/api/v1/jobs/{job_id}/mesh/WT").status_code == 200
    cached = dbmod.storage_root() / "meshes" / f"{job_id}_WT_improved.glb"
    assert cached.is_file()

    session = dbmod.get_session()
    study_id = session.get(dbmod.InferenceJob, job_id).study_id
    session.close()
    assert client.delete(f"/api/v1/studies/{study_id}").status_code == 200

    assert not cached.exists()
    assert client.get(f"/api/v1/jobs/{job_id}/mesh/WT").status_code == 404


def test_mesh_cache_is_read_only_for_known_jobs_and_variants(monkeypatch):
    """The mesh endpoint used to serve any existing file its cache name led
    to, before checking job_id or variant: a file for an unknown job, and,
    through a variant containing "..", a .glb outside storage/meshes."""
    import uuid as _uuid

    meshes = dbmod.storage_root() / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    unknown = str(_uuid.uuid4())
    (meshes / f"{unknown}_WT_improved.glb").write_bytes(b"glTF planted for an unknown job")
    r = client.get(f"/api/v1/jobs/{unknown}/mesh/WT")
    assert r.status_code == 404 and b"planted" not in r.content

    job_id = _complete_baseline_job_with_mesh(monkeypatch, "mesh variant test")
    (dbmod.storage_root() / "outside.glb").write_bytes(b"glTF planted outside the cache")
    # The directory lets the ".." resolve on POSIX as well as on Windows.
    (meshes / f"{job_id}_WT_x").mkdir(exist_ok=True)
    r = client.get(f"/api/v1/jobs/{job_id}/mesh/WT", params={"variant": "x/../../outside"})
    assert r.status_code == 400 and b"planted" not in r.content


def test_unexpected_exception_returns_structured_json_not_plaintext(monkeypatch):
    """Manual-acceptance-testing finding (2026-12-05, item 3): an unexpected
    (non-HTTPException) exception anywhere in an endpoint used to fall
    through to Starlette's default handler, a bare plain-text 500 body a
    frontend can't parse as a structured error. The real root cause this
    directive reported (mesh.py's '<I4' TypeError) is already fixed
    directly, but this proves the safety net independently of that one bug.

    Uses a dedicated TestClient with raise_server_exceptions=False: the
    shared module-level `client` re-raises in-process for debuggability
    (the normal, desired behavior for every OTHER test in this file), so
    it would never actually observe the handler's response here."""
    import oncoscope.api.main as main_mod

    job_id = _complete_baseline_job_with_mesh(monkeypatch, "structured 500 test")

    def boom(*args, **kwargs):
        raise RuntimeError("simulated unexpected failure, not an HTTPException")

    monkeypatch.setattr(main_mod, "extract_mesh", boom)

    from fastapi.testclient import TestClient as _TestClient

    lenient_client = _TestClient(main_mod.app, raise_server_exceptions=False)
    r = lenient_client.get(f"/api/v1/jobs/{job_id}/mesh/WT", headers={"Origin": VERCEL_ORIGIN})
    assert r.status_code == 500
    body = r.json()  # must be valid JSON, not Starlette's default plain-text body
    assert "detail" in body
    # CORS wraps the 500 handler too, so a cross-origin frontend can read this error.
    assert r.headers["access-control-allow-origin"] == VERCEL_ORIGIN


def test_adamm_job_mode_persists_net_ed_et_voxels_and_correct_variant(monkeypatch):
    """New AdaMM job mode (primary methodology, 2026-12-05 research
    realignment): verifies the dispatch actually calls run_adamm_inference
    (not the legacy run_inference), persists net_voxels/ed_voxels/et_voxels
    (not tc_voxels/wt_voxels), and tags the row model_variant="adamm"."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "adamm job mode test"}).json()["id"]
    _register_real_adamm_study_files(study_id)
    validate_response = client.post(f"/api/v1/studies/{study_id}/validate").json()
    assert validate_response["status"] == "validated", validate_response

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    mask[0, 0:2, 0:2, 0:2] = 1  # NET: 8 voxels
    mask[1, 2:4, 2:4, 2:4] = 1  # ED: 8 voxels

    def fake_run_adamm_inference(**kwargs):
        assert "checkpoint_path" in kwargs and "modality_paths" in kwargs
        return AdaMMInferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
            affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=["T1", "T1Gd", "T2", "FLAIR"],
            missing_modalities=[], latency_seconds=0.01, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_adamm_inference", fake_run_adamm_inference)
    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    session = dbmod.get_session()
    row = session.query(dbmod.InferenceResultRow).filter(dbmod.InferenceResultRow.job_id == job_id).one()
    assert row.model_variant == "adamm"
    assert row.net_voxels == 8
    assert row.ed_voxels == 8
    assert row.et_voxels == 0
    assert row.tc_voxels is None and row.wt_voxels is None
    session.close()


def test_reopening_a_completed_job_never_reruns_inference(monkeypatch):
    """Manual-acceptance-testing finding (2026-12-05, item 6): reopening a
    completed study must read the persisted mask/result, never re-invoke
    the model. After the job completes, run_adamm_inference is replaced
    with a function that fails the test if called again, then every
    endpoint a "reopen" would hit (job status, result, measurements,
    mesh, slice, export/json) is called twice in a row -- proving neither
    the first nor a repeat view triggers a fresh inference pass, for both
    the complete-modality and missing-modality case."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult

    for missing in ([], ["T1Gd"]):
        study_id = client.post("/api/v1/studies", json={"name": f"reopen test missing={missing}"}).json()["id"]
        modalities = [m for m in ("T1", "T1Gd", "T2", "FLAIR") if m not in missing]
        _register_real_adamm_study_files(study_id, modalities=modalities)
        validate_response = client.post(f"/api/v1/studies/{study_id}/validate").json()
        assert validate_response["status"] == "validated", validate_response

        mask = np.zeros((3, 16, 16, 16), dtype="uint8")
        mask[1, 4:12, 4:12, 4:12] = 1  # ED: a real surface to mesh

        def fake_run_adamm_inference(**kwargs):
            return AdaMMInferenceResult(
                probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
                affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=modalities,
                missing_modalities=missing, latency_seconds=0.01, device="cpu",
            )

        monkeypatch.setattr(main_mod, "run_adamm_inference", fake_run_adamm_inference)
        monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)

        job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
        status = None
        for _ in range(20):
            status = client.get(f"/api/v1/jobs/{job_id}").json()
            if status["status"] in ("completed", "failed"):
                break
            _time.sleep(0.1)
        assert status["status"] == "completed", status

        def inference_must_not_rerun(**kwargs):
            raise AssertionError("reopening a completed job must not re-invoke inference")

        monkeypatch.setattr(main_mod, "run_adamm_inference", inference_must_not_rerun)

        for _ in range(2):  # first "open" and one "reopen" -- neither may touch the model
            assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
            assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 200
            assert client.get(f"/api/v1/jobs/{job_id}/measurements").status_code == 200
            assert client.get(f"/api/v1/jobs/{job_id}/mesh/ED").status_code == 200
            assert client.get(f"/api/v1/jobs/{job_id}/slices/axial/8").status_code == 200
            assert client.get(f"/api/v1/jobs/{job_id}/export/json").status_code == 200


def test_adamm_job_export_json_reports_adamm_variant_with_real_region_values(monkeypatch):
    """Real bug found and fixed (2026-12-05, independent audit): export_json
    used to call get_measurements(job_id) with no variant argument, so its
    default ("improved") was reported for an AdaMM job's export even though
    "job" correctly said model_variant="adamm" -- a semantic mislabeling
    that a mere HTTP-200 check would never catch. This asserts the actual
    reported variant AND that the per-region voxel/volume values (NET=8,
    ED=8, ET=0 from the mask this test constructs) are the real numbers,
    not just that the endpoint responds."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "adamm export json variant test"}).json()["id"]
    _register_real_adamm_study_files(study_id)
    client.post(f"/api/v1/studies/{study_id}/validate")

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")
    mask[0, 0:2, 0:2, 0:2] = 1  # NET: 8 voxels
    mask[1, 2:4, 2:4, 2:4] = 1  # ED: 8 voxels

    def fake_run_adamm_inference(**kwargs):
        return AdaMMInferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
            affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=["T1", "T1Gd", "T2", "FLAIR"],
            missing_modalities=[], latency_seconds=0.01, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_adamm_inference", fake_run_adamm_inference)
    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    export = client.get(f"/api/v1/jobs/{job_id}/export/json").json()
    assert export["job"]["model_variant"] == "adamm"
    assert export["measurements"]["variant"] == "adamm"  # not "improved" -- the real bug
    assert export["measurements"]["NET"]["lesion_count"] == 1
    assert export["measurements"]["NET"]["total_volume_mm3"] == 8.0
    assert export["measurements"]["ED"]["lesion_count"] == 1
    assert export["measurements"]["ED"]["total_volume_mm3"] == 8.0
    assert export["measurements"]["ET"]["lesion_count"] == 0


def test_legacy_job_export_json_still_defaults_to_improved_variant(monkeypatch):
    """Preserves legacy compatibility: a non-AdaMM job's export must keep
    reporting variant="improved" exactly as before this fix."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.predict import InferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "legacy export json variant test"}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    study.files.append(dbmod.StudyFile(modality="4D", relative_path="fake.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id}/validate")

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")

    def fake_run_inference(**kwargs):
        return InferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, affine=np.eye(4),
            original_shape=mask.shape[1:], present_modalities=["FLAIR", "T1w", "T1gd", "T2w"],
            missing_modalities=[], latency_seconds=0.01, peak_rss_mb=None, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_inference", fake_run_inference)
    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: True)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "baseline"}).json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    export = client.get(f"/api/v1/jobs/{job_id}/export/json").json()
    assert export["job"]["model_variant"] != "adamm"
    assert export["measurements"]["variant"] == "improved"


def test_adamm_job_mode_fails_explicitly_without_a_registered_checkpoint(monkeypatch):
    import oncoscope.api.main as main_mod

    study_id = client.post("/api/v1/studies", json={"name": "adamm unavailable test"}).json()["id"]
    _register_real_adamm_study_files(study_id)
    client.post(f"/api/v1/studies/{study_id}/validate")
    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: False)

    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
    import time as _time
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "failed"
    assert "AdaMM" in status["error_detail"]


def test_adamm_job_submission_not_blocked_by_legacy_checkpoint_unavailability(monkeypatch):
    """Real bug found and fixed (2026-12-05): submit_job's legacy-baseline-
    checkpoint gate used to run unconditionally -- an "adamm" job could be
    rejected with a 503 about the LEGACY checkpoint being unavailable,
    which has nothing to do with whether AdaMM's own checkpoint is ready."""
    import oncoscope.api.main as main_mod

    monkeypatch.setattr(main_mod, "_checkpoint_available", lambda: False)
    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)

    study_id = client.post("/api/v1/studies", json={"name": "legacy checkpoint unavailable"}).json()["id"]
    _register_real_adamm_study_files(study_id)
    client.post(f"/api/v1/studies/{study_id}/validate")

    r_adamm = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"})
    assert r_adamm.status_code == 200, r_adamm.json()

    study_id_2 = client.post("/api/v1/studies", json={"name": "legacy checkpoint unavailable, baseline mode"}).json()["id"]
    session = dbmod.get_session()
    study2 = session.get(dbmod.Study, study_id_2)
    for modality in ("FLAIR", "T1w", "T1gd", "T2w"):
        study2.files.append(dbmod.StudyFile(modality=modality, relative_path=f"fake_{modality}.nii.gz"))
    session.commit()
    session.close()
    client.post(f"/api/v1/studies/{study_id_2}/validate")
    r_baseline = client.post(f"/api/v1/studies/{study_id_2}/jobs", json={"mode": "baseline"})
    assert r_baseline.status_code == 503


# ---------------------------------------------------------------------------
# Backend-correction directive (2026-12-05, "FINAL ADAMM BACKEND INTEGRATION
# CLOSURE", item 1, CRITICAL): validate_study previously invalidated an AdaMM
# study on ANY missing modality, even though the whole point of AdaMM's
# Adapter Bank is running on incomplete modality sets. These tests exercise
# every one of the 15 nonempty T1/T1Gd/T2/FLAIR combinations directly at the
# API level (real NIfTI files, real geometry checks) -- without ever calling
# run_adamm_inference, so none of this adds CPU load on top of the live
# corrected training run.
# ---------------------------------------------------------------------------

ALL_ADAMM_MODALITIES = ("T1", "T1Gd", "T2", "FLAIR")


def _all_nonempty_combinations(items: tuple) -> list[tuple]:
    from itertools import combinations

    out = []
    for r in range(1, len(items) + 1):
        out.extend(combinations(items, r))
    return out


@pytest.mark.parametrize("present_modalities", _all_nonempty_combinations(ALL_ADAMM_MODALITIES))
def test_validate_accepts_every_nonempty_adamm_modality_combination(present_modalities):
    r = client.post("/api/v1/studies", json={"name": f"adamm combo {present_modalities}", "pipeline": "adamm"})
    study_id = r.json()["id"]
    _register_real_adamm_study_files(study_id, modalities=present_modalities)
    body = client.post(f"/api/v1/studies/{study_id}/validate").json()
    assert body["status"] == "validated", body
    assert body["resolved_pipeline"] == "adamm"
    assert set(body["missing_modalities"]) == set(ALL_ADAMM_MODALITIES) - set(present_modalities)


def test_validate_rejects_adamm_study_with_every_modality_missing():
    r = client.post("/api/v1/studies", json={"name": "adamm nothing uploaded", "pipeline": "adamm"})
    study_id = r.json()["id"]
    body = client.post(f"/api/v1/studies/{study_id}/validate").json()
    assert body["status"] == "invalid", body
    assert set(body["missing_modalities"]) == set(ALL_ADAMM_MODALITIES)
    assert "error_detail" in body


def test_validate_rejects_adamm_study_with_geometrically_incompatible_files():
    import nibabel as nib
    import numpy as np

    r = client.post("/api/v1/studies", json={"name": "adamm bad geometry", "pipeline": "adamm"})
    study_id = r.json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    shapes = {"T1": (8, 8, 8), "FLAIR": (10, 10, 10)}  # mismatched shapes -- not spatially aligned
    for modality, shape in shapes.items():
        rel_path = f"{study_id}/{modality}_badgeom.nii.gz"
        abs_path = dbmod.storage_root() / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(abs_path))
        study.files.append(dbmod.StudyFile(modality=modality, relative_path=rel_path))
    session.commit()
    session.close()
    body = client.post(f"/api/v1/studies/{study_id}/validate").json()
    assert body["status"] == "invalid", body
    assert "error_detail" in body


def test_job_submission_accepts_a_valid_incomplete_adamm_study(monkeypatch):
    """Directive item 1's own explicit requirement: job submission must
    accept a valid INCOMPLETE AdaMM study -- without launching expensive
    real inference. run_adamm_inference is monkeypatched to a fast no-op
    (same established pattern as
    test_adamm_job_mode_persists_net_ed_et_voxels_and_correct_variant)."""
    import time as _time

    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult

    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)

    study_id = client.post("/api/v1/studies", json={"name": "adamm incomplete job", "pipeline": "adamm"}).json()["id"]
    _register_real_adamm_study_files(study_id, modalities=("T1", "FLAIR"))  # missing T1Gd, T2
    validate_response = client.post(f"/api/v1/studies/{study_id}/validate").json()
    assert validate_response["status"] == "validated", validate_response

    mask = np.zeros((3, 8, 8, 8), dtype="uint8")

    def fake_run_adamm_inference(**kwargs):
        return AdaMMInferenceResult(
            probabilities=mask.astype("float32"), binary_masks=mask, presence_probabilities=None,
            affine=np.eye(4), original_shape=mask.shape[1:], present_modalities=["T1", "FLAIR"],
            missing_modalities=["T1Gd", "T2"], latency_seconds=0.01, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_adamm_inference", fake_run_adamm_inference)

    r = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"})
    assert r.status_code == 200, r.json()
    job_id = r.json()["job_id"]
    status = None
    for _ in range(20):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status["status"] == "completed", status

    result = client.get(f"/api/v1/jobs/{job_id}/result").json()
    assert result["model_variant"] == "adamm"
    assert set(result["voxel_counts"].keys()) == {"NET", "ED", "ET"}
    assert set(result["missing_modalities"]) == {"T1Gd", "T2"}


def test_dataset_summary_exposes_primary_adamm_dataset_alongside_historical_msd():
    """Backend-correction directive (2026-12-05, item 5): this endpoint
    previously served ONLY historical MSD Task01 fields -- real
    Pretreat-MetsToBrain-Masks dataset/split/checkpoint info must now also
    be present, additively (patient_count etc. must still work unchanged
    for frontend/src/research.tsx)."""
    body = client.get("/api/v1/system/dataset-summary").json()
    assert "primary_dataset_pretreat_metstobrain_masks" in body
    primary = body["primary_dataset_pretreat_metstobrain_masks"]
    assert "checkpoint_provenance" in primary
    assert primary["checkpoint_provenance"]["state"] in ("unavailable", "available", "trained", "evaluated")


def test_model_provenance_exposes_primary_adamm_provenance_alongside_historical():
    body = client.get("/api/v1/research/model-provenance").json()
    assert "primary_methodology_adamm" in body
    assert "checkpoint_provenance" in body["primary_methodology_adamm"]


def test_robustness_results_discloses_primary_methodology_note():
    body = client.get("/api/v1/research/robustness-results").json()
    assert "primary_methodology_note" in body


# ---------------------------------------------------- spatial refinement (2026-12-06) ---

def _completed_adamm_job_for_refinement(monkeypatch):
    """A completed AdaMM job on a 20^3 volume with T1Gd missing: one lesion
    (ED shell around an ET core) inside a 16^3 'brain', an isolated 8 mm^3
    edema fragment inside the brain and 8 ED voxels outside it."""
    import time as _time

    import nibabel as nib
    import numpy as np
    import oncoscope.api.main as main_mod
    from oncoscope.inference.adamm_predict import AdaMMInferenceResult

    study_id = client.post("/api/v1/studies", json={"name": "refinement test"}).json()["id"]
    session = dbmod.get_session()
    study = session.get(dbmod.Study, study_id)
    brain = np.zeros((20, 20, 20), dtype=np.float32)
    brain[2:18, 2:18, 2:18] = 100.0
    for modality in ("T1", "T2", "FLAIR"):
        rel_path = f"{study_id}/{modality}_brain.nii.gz"
        abs_path = dbmod.storage_root() / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(brain, np.eye(4)), str(abs_path))
        study.files.append(dbmod.StudyFile(modality=modality, relative_path=rel_path))
    session.commit()
    session.close()
    assert client.post(f"/api/v1/studies/{study_id}/validate").json()["status"] == "validated"

    masks = np.zeros((3, 20, 20, 20), dtype=np.uint8)
    masks[1, 4:12, 4:12, 4:12] = 1
    masks[1, 6:10, 6:10, 6:10] = 0
    masks[2, 6:10, 6:10, 6:10] = 1
    masks[1, 14:16, 14:16, 14:16] = 1
    masks[1, 0:2, 0:2, 0:2] = 1

    def fake_run_adamm_inference(**kwargs):
        return AdaMMInferenceResult(
            probabilities=masks.astype("float32"), binary_masks=masks, presence_probabilities=None,
            affine=np.eye(4), original_shape=masks.shape[1:], present_modalities=["T1", "T2", "FLAIR"],
            missing_modalities=["T1Gd"], latency_seconds=0.01, device="cpu",
        )

    monkeypatch.setattr(main_mod, "run_adamm_inference", fake_run_adamm_inference)
    monkeypatch.setattr(main_mod, "_adamm_student_available", lambda: True)
    job_id = client.post(f"/api/v1/studies/{study_id}/jobs", json={"mode": "adamm"}).json()["job_id"]
    status = None
    for _ in range(50):
        status = client.get(f"/api/v1/jobs/{job_id}").json()["status"]
        if status in ("completed", "failed"):
            break
        _time.sleep(0.1)
    assert status == "completed"
    return job_id


def _calibrated_refinement(monkeypatch):
    import oncoscope.api.main as main_mod
    from oncoscope.postprocessing.spatial_refinement import RefinementConfig

    config = RefinementConfig("C_test", foreground_mask=True, core_min_volume_mm3=5.0, edema_min_volume_mm3=50.0)
    record = {"protocol_canonical_sha256": "test-protocol", "frozen_at": "2026-12-06T00:00:00+00:00", "test_verdict": None}
    monkeypatch.setattr(main_mod, "load_selected_refinement_config", lambda: (config, record))


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def test_refinement_is_a_separate_variant_and_the_adamm_result_never_changes(monkeypatch):
    import nibabel as nib
    import numpy as np

    job_id = _completed_adamm_job_for_refinement(monkeypatch)
    _calibrated_refinement(monkeypatch)
    before = client.get(f"/api/v1/jobs/{job_id}/result").json()
    assert before["available_variants"] == ["adamm"] and before["refinement"] is None
    assert client.get(f"/api/v1/jobs/{job_id}/measurements?variant=refined").status_code == 404
    assert client.get(f"/api/v1/jobs/{job_id}/refinement").status_code == 404
    original_path = dbmod.storage_root() / before["mask_path"]
    original_sha = _sha256_bytes(original_path.read_bytes())
    adamm_measurements = client.get(f"/api/v1/jobs/{job_id}/measurements?variant=adamm").json()

    # A T1Gd uploaded after the job ran was not an inference input, so it must not widen the
    # foreground: it is nonzero everywhere and would otherwise keep the 8 voxels outside the brain.
    session = dbmod.get_session()
    study = session.get(dbmod.InferenceJob, job_id).study
    late_path = f"{study.id}/T1Gd_uploaded_later.nii.gz"
    nib.save(nib.Nifti1Image(np.full((20, 20, 20), 50.0, dtype=np.float32), np.eye(4)), str(dbmod.storage_root() / late_path))
    study.files.append(dbmod.StudyFile(modality="T1Gd", relative_path=late_path))
    session.commit()
    session.close()

    r = client.post(f"/api/v1/jobs/{job_id}/refinement")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created"] is True and body["variant"] == "refined"
    assert body["voxels_before"] == {"NET": 0, "ED": 464, "ET": 64}
    assert body["voxels_after"] == {"NET": 0, "ED": 448, "ET": 64}
    assert body["removed_outside_foreground_voxels"] == {"NET": 0, "ED": 8, "ET": 0}
    assert body["components_removed"] == 1 and body["removed_component_volume_mm3"] == 8.0
    assert body["foreground_modalities"] == ["FLAIR", "T1", "T2"]
    assert body["source_mask_sha256"] == original_sha
    assert body["config"]["name"] == "C_test" and body["protocol_canonical_sha256"] == "test-protocol"

    # Baseline immutability: the AdaMM mask file, its measurements and its default exports are unchanged.
    assert _sha256_bytes(original_path.read_bytes()) == original_sha
    assert client.get(f"/api/v1/jobs/{job_id}/measurements?variant=adamm").json() == adamm_measurements
    assert _sha256_bytes(client.get(f"/api/v1/jobs/{job_id}/export/nifti").content) == original_sha
    default_export = client.get(f"/api/v1/jobs/{job_id}/export/json").json()
    assert default_export["variant"] == "adamm" and default_export["measurements"] == adamm_measurements

    # The refined variant drives measurements, exports, slices and meshes consistently.
    refined = client.get(f"/api/v1/jobs/{job_id}/measurements?variant=refined").json()
    assert refined["variant"] == "refined"
    assert refined["ED"]["total_volume_mm3"] == 448.0
    assert (adamm_measurements["ED"]["lesion_count"], refined["ED"]["lesion_count"]) == (3, 1)
    assert refined["ET"] == adamm_measurements["ET"], "the kept lesion keeps its exact labels"
    nifti = client.get(f"/api/v1/jobs/{job_id}/export/nifti?variant=refined")
    assert nifti.status_code == 200 and "refined" in nifti.headers["content-disposition"]
    assert _sha256_bytes(nifti.content) == body["refined_mask_sha256"]
    exported_path = TMP_ROOT / f"{job_id}_refined_export.nii.gz"
    exported_path.write_bytes(nifti.content)
    exported = np.asarray(nib.load(str(exported_path)).dataobj)
    assert exported.shape == (20, 20, 20, 3) and int(exported[..., 1].sum()) == 448 and not exported[0:2, 0:2, 0:2].any()
    exported_json = client.get(f"/api/v1/jobs/{job_id}/export/json?variant=refined").json()
    assert exported_json["variant"] == "refined" and exported_json["measurements"] == refined
    assert exported_json["job"]["available_variants"] == ["adamm", "refined"]
    assert exported_json["job"]["refinement"]["refined_mask_sha256"] == body["refined_mask_sha256"]
    sliced = client.get(f"/api/v1/jobs/{job_id}/slices/axial/15?region=ED&variant=refined")
    assert sliced.status_code == 200 and sliced.json()["variant"] == "refined"
    mesh = client.get(f"/api/v1/jobs/{job_id}/mesh/ED?variant=refined")
    assert mesh.status_code == 200 and mesh.content[:4] == b"glTF"

    # Idempotent: a second request returns the stored variant instead of recomputing it.
    again = client.post(f"/api/v1/jobs/{job_id}/refinement").json()
    assert again["created"] is False and again["refined_mask_sha256"] == body["refined_mask_sha256"]
    assert client.get(f"/api/v1/jobs/{job_id}/refinement").json()["refined_mask_sha256"] == body["refined_mask_sha256"]


def test_refinement_mask_is_written_under_a_deep_storage_root(monkeypatch, tmp_path):
    """Regression, found by scripts/verify_http_refinement.py on 2026-12-06: the refined mask
    was first written to ".<final name>.<uuid hex>.tmp.nii.gz", 42 characters longer than the
    final file. Under a deep storage root that temporary path passed Windows' 260-character
    limit (long paths disabled) and the POST failed with 500, although the final file fit.
    With this root the final path is about 246 characters: on such a machine the test fails
    if the temporary name grows longer than the final one again."""
    root = str(tmp_path / "deep")
    if len(root) > 140:
        pytest.skip("the temporary directory is already too deep for this check")
    monkeypatch.setenv("ONCOSCOPE_STORAGE_ROOT", root + "x" * (140 - len(root)))
    job_id = _completed_adamm_job_for_refinement(monkeypatch)
    _calibrated_refinement(monkeypatch)

    r = client.post(f"/api/v1/jobs/{job_id}/refinement")
    assert r.status_code == 200, r.text
    refined_path = dbmod.storage_root() / r.json()["refined_mask"]
    assert refined_path.exists() and len(str(refined_path)) < 260
    assert not [p.name for p in refined_path.parent.iterdir() if p.name.startswith(".")], "no temporary file is left behind"


def test_refinement_refuses_legacy_unknown_and_uncalibrated_requests(monkeypatch):
    import oncoscope.api.main as main_mod

    assert client.post("/api/v1/jobs/does-not-exist/refinement").status_code == 404
    adamm_job = _completed_adamm_job_for_refinement(monkeypatch)

    def not_calibrated():
        raise FileNotFoundError("configs/spatial_refinement_selected.json")

    monkeypatch.setattr(main_mod, "load_selected_refinement_config", not_calibrated)
    r = client.post(f"/api/v1/jobs/{adamm_job}/refinement")
    assert r.status_code == 503 and "not calibrated" in r.json()["detail"]
    assert client.get(f"/api/v1/jobs/{adamm_job}/measurements?variant=bogus").status_code == 400
    assert client.get(f"/api/v1/jobs/{adamm_job}/export/nifti?variant=bogus").status_code == 400

    _calibrated_refinement(monkeypatch)
    legacy_job = _complete_baseline_job_with_mesh(monkeypatch, "legacy refinement refusal")
    assert client.post(f"/api/v1/jobs/{legacy_job}/refinement").status_code == 400
    assert client.get(f"/api/v1/jobs/{legacy_job}/result").json()["available_variants"] == ["improved"]
