"""Portable offline demo: the frontend served by FastAPI, the limits for
public (unauthenticated) use, and the demo controller's safety checks.
No model inference; uses an isolated database and storage like
tests/test_api_v1.py (whichever test module is imported first sets them)."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="oncoscope_demo_test_"))
os.environ.setdefault("ONCOSCOPE_DB_PATH", str(_TMP / "test.db"))
os.environ.setdefault("ONCOSCOPE_STORAGE_ROOT", str(_TMP / "storage"))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from oncoscope.api import limits  # noqa: E402
from oncoscope.api import main as mainmod  # noqa: E402
from oncoscope.storage import db as dbmod  # noqa: E402

client = TestClient(mainmod.app)
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _db():
    dbmod.init_db()
    yield


@pytest.fixture()
def dist(tmp_path, monkeypatch):
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "visual-kit").mkdir()
    (root / "index.html").write_text("<!doctype html><title>OncoScope</title>", encoding="utf-8")
    (root / "assets" / "index-abc123.js").write_text("console.log('app')", encoding="utf-8")
    (root / "assets" / "font-x.woff2").write_bytes(b"wOF2")
    (root / "visual-kit" / "hero.png").write_bytes(b"\x89PNG")
    (tmp_path / "secret.txt").write_text("outside the build", encoding="utf-8")
    monkeypatch.setenv("ONCOSCOPE_FRONTEND_DIST", str(root))
    return root


# ------------------------------------------------------- frontend serving ---

def test_frontend_is_not_served_unless_configured(monkeypatch):
    monkeypatch.delenv("ONCOSCOPE_FRONTEND_DIST", raising=False)
    r = client.get("/")
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}


def test_index_and_client_side_routes_get_index_html(dist):
    for path in ("/", "/workspace/studies", "/workspace/viewer/3f2a", "/index.html"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers["content-type"].startswith("text/html")
        assert r.headers["cache-control"] == "no-cache"
        assert "OncoScope" in r.text


def test_build_files_are_served_with_explicit_types_and_caching(dist):
    js = client.get("/assets/index-abc123.js")
    assert js.status_code == 200 and js.text == "console.log('app')"
    assert js.headers["content-type"] == "text/javascript; charset=utf-8"
    assert "immutable" in js.headers["cache-control"]
    assert client.get("/assets/font-x.woff2").headers["content-type"] == "font/woff2"
    png = client.get("/visual-kit/hero.png")
    assert png.headers["content-type"] == "image/png" and png.headers["cache-control"] == "no-cache"
    head = client.head("/")
    assert head.status_code == 200 and head.content == b""


def test_missing_files_and_api_paths_keep_json_404s(dist):
    assert client.get("/assets/missing.js").status_code == 404
    unknown_api = client.get("/api/v1/no-such-endpoint")
    assert unknown_api.status_code == 404 and unknown_api.json() == {"detail": "Not Found"}
    assert client.get("/api").status_code == 404
    missing_study = client.get("/api/v1/studies/not-a-study")
    assert missing_study.status_code == 404 and "not-a-study" in missing_study.json()["detail"]
    # A wrong method on an API route is still 405, not swallowed by the frontend.
    assert client.get("/api/v1/studies/x/validate").status_code == 405
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/%2e%2e/secret.txt", "/..%5csecret.txt", "/assets/..%2f..%2fsecret.txt"])
def test_paths_outside_the_build_are_refused(dist, path):
    r = client.get(path)
    assert r.status_code == 404 and "outside the build" not in r.text


@pytest.mark.parametrize("path", ["/../secret.txt", "/assets/../../secret.txt", "/..\\secret.txt", "/" + str(Path(tempfile.gettempdir()).anchor) + "secret.txt"])
def test_frontend_response_never_leaves_the_build(dist, path):
    # The HTTP client may normalise ".." before sending; this checks the
    # server-side resolution itself.
    from oncoscope.api.frontend import frontend_response

    assert frontend_response(dist, path) is None


# ---------------------------------------------------------- request guard ---

def _guarded_app() -> TestClient:
    async def echo(request):
        body = await request.body()
        return JSONResponse({"bytes": len(body)})

    return TestClient(limits.RequestGuard(Starlette(routes=[Route("/echo", echo, methods=["GET", "POST", "DELETE"])])))


def test_body_over_the_limit_is_refused_before_reading(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_REQUEST_BYTES", "1000")
    r = client.post("/api/v1/studies", content=b"x" * 2000, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and "1000 byte limit" in r.json()["detail"]
    r = client.post("/api/v1/studies", json={"name": "small enough"})
    assert r.status_code == 200


def test_chunked_body_over_the_limit_is_stopped(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_REQUEST_BYTES", "1000")
    study_id = client.post("/api/v1/studies", json={"name": "chunked"}).json()["id"]

    def chunks():
        yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.nii.gz\"\r\n\r\n"
        for _ in range(10):
            yield b"0" * 500

    r = client.post(f"/api/v1/studies/{study_id}/upload", params={"modality": "T1"}, content=chunks(),
                    headers={"Content-Type": "multipart/form-data; boundary=b"})
    # The API-key middleware wraps errors raised while reading the body, so
    # this checks the guard's own 413 arrives, not FastAPI's generic 400.
    assert r.status_code == 413 and "1000 byte limit" in r.json()["detail"]


def test_chunked_body_within_the_limit_reaches_the_app(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_REQUEST_BYTES", "1000")
    r = _guarded_app().post("/echo", content=iter([b"a" * 400, b"b" * 400]))
    assert r.status_code == 200 and r.json() == {"bytes": 800}


def test_chunked_body_over_the_limit_gets_only_the_413(monkeypatch):
    # A bare Starlette endpoint raises on the disconnect the guard shows it;
    # the client must still get the 413 and the error must not escape.
    monkeypatch.setenv("ONCOSCOPE_MAX_REQUEST_BYTES", "1000")
    r = _guarded_app().post("/echo", content=iter([b"a" * 600, b"b" * 600]))
    assert r.status_code == 413 and "1000 byte limit" in r.json()["detail"]


def test_default_body_limit_follows_the_upload_limit(monkeypatch):
    monkeypatch.delenv("ONCOSCOPE_MAX_REQUEST_BYTES", raising=False)
    assert limits.max_request_bytes() == limits.filesmod.MAX_UPLOAD_BYTES + (1 << 20)


def test_rate_limits_are_off_unless_configured(monkeypatch):
    monkeypatch.delenv("ONCOSCOPE_RATE_LIMIT_PER_MINUTE", raising=False)
    monkeypatch.delenv("ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE", raising=False)
    app = _guarded_app()
    assert all(app.get("/echo").status_code == 200 for _ in range(50))


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_RATE_LIMIT_PER_MINUTE", "3")
    app = _guarded_app()
    assert [app.get("/echo").status_code for _ in range(3)] == [200, 200, 200]
    r = app.get("/echo")
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_write_limit_applies_to_writes_only(monkeypatch):
    monkeypatch.delenv("ONCOSCOPE_RATE_LIMIT_PER_MINUTE", raising=False)
    monkeypatch.setenv("ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE", "2")
    app = _guarded_app()
    assert [app.post("/echo").status_code for _ in range(3)] == [200, 200, 429]
    assert app.get("/echo").status_code == 200


def test_client_key_trusts_the_proxy_header_only_from_loopback(monkeypatch):
    def scope(host, forwarded=None):
        headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
        return {"client": (host, 1234), "headers": headers}

    monkeypatch.setenv("ONCOSCOPE_TRUST_LOOPBACK_PROXY", "1")
    # tailscaled overwrites the header; only its own (last) entry counts.
    assert limits.client_key(scope("127.0.0.1", "6.6.6.6, 203.0.113.9")) == "203.0.113.9"
    assert limits.client_key(scope("127.0.0.1")) == "127.0.0.1"
    assert limits.client_key(scope("192.168.1.20", "203.0.113.9")) == "192.168.1.20"
    monkeypatch.delenv("ONCOSCOPE_TRUST_LOOPBACK_PROXY")
    assert limits.client_key(scope("127.0.0.1", "203.0.113.9")) == "127.0.0.1"


# ----------------------------------------------------- inference capacity ---

def test_inference_slots_bound_concurrency(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_CONCURRENT_INFERENCE", "1")
    slots = limits.InferenceSlots()
    release, entered = threading.Event(), []

    def worker(name):
        with slots.slot():
            entered.append(name)
            release.wait(5)

    first = threading.Thread(target=worker, args=("first",))
    first.start()
    time.sleep(0.2)
    second = threading.Thread(target=worker, args=("second",))
    second.start()
    time.sleep(0.3)
    assert entered == ["first"]
    release.set()
    first.join(5)
    second.join(5)
    assert entered == ["first", "second"]


def test_inference_slots_unbounded_by_default(monkeypatch):
    monkeypatch.delenv("ONCOSCOPE_MAX_CONCURRENT_INFERENCE", raising=False)
    slots, inside = limits.InferenceSlots(), []

    def second():
        with slots.slot():
            inside.append("second")

    with slots.slot():
        t = threading.Thread(target=second)
        t.start()
        t.join(2)
        assert inside == ["second"]  # entered while the first slot was still held


def _validated_study(name):
    session = dbmod.get_session()
    study = dbmod.Study(name=name, status="validated", pipeline="adamm")
    session.add(study)
    session.commit()
    study_id = study.id
    session.close()
    return study_id


def test_pending_job_limit_refuses_with_503(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_PENDING_JOBS", "1")
    session = dbmod.get_session()
    queued = dbmod.InferenceJob(study_id=_validated_study("busy"), mode="adamm", status="queued")
    session.add(queued)
    session.commit()
    try:
        r = client.post(f"/api/v1/studies/{_validated_study('refused')}/jobs", json={"mode": "adamm"})
        assert r.status_code == 503 and r.headers["retry-after"] == "30"
        assert "busy" in r.json()["detail"]
    finally:
        queued.status = "failed"
        session.commit()
        session.close()


def test_job_cancelled_while_waiting_for_a_slot_is_not_run():
    session = dbmod.get_session()
    job = dbmod.InferenceJob(study_id=_validated_study("cancelled"), mode="adamm", status="cancelled")
    session.add(job)
    session.commit()
    job_id = job.id
    session.close()
    mainmod._run_job(job_id)
    session = dbmod.get_session()
    assert session.get(dbmod.InferenceJob, job_id).status == "cancelled"
    session.close()


# ------------------------------------------------- storage and input size ---

def test_storage_limit_refuses_uploads_with_507(monkeypatch, tmp_path):
    monkeypatch.setenv("ONCOSCOPE_STORAGE_ROOT", str(tmp_path / "storage"))
    (tmp_path / "storage").mkdir()
    (tmp_path / "storage" / "existing.bin").write_bytes(b"0" * 900)
    monkeypatch.setenv("ONCOSCOPE_MAX_STORAGE_BYTES", "1000")
    study_id = client.post("/api/v1/studies", json={"name": "full"}).json()["id"]
    r = client.post(f"/api/v1/studies/{study_id}/upload", params={"modality": "T1"}, files={"file": ("a.nii.gz", b"1" * 200)})
    assert r.status_code == 507 and "storage is full" in r.json()["detail"]
    monkeypatch.delenv("ONCOSCOPE_MAX_STORAGE_BYTES")
    r = client.post(f"/api/v1/studies/{study_id}/upload", params={"modality": "T1"}, files={"file": ("a.nii.gz", b"1" * 200)})
    assert r.status_code == 200


def _upload_volume(study_id, modality, data):
    path = Path(tempfile.mkdtemp()) / f"{modality}.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    r = client.post(f"/api/v1/studies/{study_id}/upload", params={"modality": modality}, files={"file": (path.name, path.read_bytes())})
    assert r.status_code == 200, r.text


def test_oversized_volume_is_an_invalid_study_not_a_server_error(monkeypatch):
    monkeypatch.setenv("ONCOSCOPE_MAX_VOXELS", "100000")
    study_id = client.post("/api/v1/studies", json={"name": "big", "pipeline": "adamm"}).json()["id"]
    _upload_volume(study_id, "FLAIR", np.zeros((64, 64, 64), dtype=np.float32))  # 262,144 voxels
    r = client.post(f"/api/v1/studies/{study_id}/validate")
    assert r.status_code == 200 and r.json()["status"] == "invalid"
    assert "limit of 100000" in r.json()["error_detail"]
    monkeypatch.delenv("ONCOSCOPE_MAX_VOXELS")
    assert client.post(f"/api/v1/studies/{study_id}/validate").json()["status"] == "validated"


@pytest.mark.parametrize("content", [b"not a nifti at all", b"\x1f\x8b\x08\x00truncated gzip"])
def test_malformed_upload_is_an_invalid_study(content):
    study_id = client.post("/api/v1/studies", json={"name": "garbage", "pipeline": "adamm"}).json()["id"]
    assert client.post(f"/api/v1/studies/{study_id}/upload", params={"modality": "T2"}, files={"file": ("x.nii.gz", content)}).status_code == 200
    r = client.post(f"/api/v1/studies/{study_id}/validate")
    assert r.status_code == 200 and r.json()["status"] == "invalid" and "malformed" in r.json()["error_detail"]


def test_two_dimensional_volume_is_invalid():
    study_id = client.post("/api/v1/studies", json={"name": "flat", "pipeline": "adamm"}).json()["id"]
    _upload_volume(study_id, "T1", np.zeros((16, 16), dtype=np.float32))
    r = client.post(f"/api/v1/studies/{study_id}/validate")
    assert r.json()["status"] == "invalid" and "dimensions" in r.json()["error_detail"]


def test_overlong_names_are_rejected_with_422():
    assert client.post("/api/v1/studies", json={"name": "x" * 201}).status_code == 422
    assert client.post("/api/v1/research/experiments", json={"name": "x" * 301}).status_code == 422


def test_experiment_results_must_be_json_inside_the_project(monkeypatch, tmp_path):
    project = tmp_path / "proj"
    (project / "artifacts").mkdir(parents=True)
    (tmp_path / "proj_old").mkdir()
    (tmp_path / "proj_old" / "x.json").write_text('{"leak": true}', encoding="utf-8")
    (project / "artifacts" / "ok.json").write_text('{"dice": 0.5}', encoding="utf-8")
    (project / "artifacts" / "bad.json").write_text("{not json", encoding="utf-8")
    (project / "notes.txt").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mainmod, "PROJECT_ROOT", project)

    def results(path):
        exp = client.post("/api/v1/research/experiments", json={"name": f"e-{path}", "results_json_path": path}).json()
        return client.get(f"/api/v1/research/experiments/{exp['id']}/results")

    assert results("artifacts/ok.json").json()["results"] == {"dice": 0.5}
    # "<root>_old" starts with "<root>": the old string-prefix check served it.
    assert results("../proj_old/x.json").status_code == 404
    assert results("notes.txt").status_code == 404
    assert results("artifacts/bad.json").status_code == 422


# ------------------------------------------------------- demo controller ---

def _democtl():
    spec = importlib.util.spec_from_file_location("democtl", REPO / "scripts" / "demo" / "democtl.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeProcess:
    def __init__(self, cmdline):
        self._cmdline = cmdline

    def cmdline(self):
        return self._cmdline


def test_only_this_bundles_server_is_recognised():
    ctl = _democtl()
    ours = ["python.exe", "-m", "uvicorn", "oncoscope.api.main:app", "--app-dir", str(ctl.ROOT), "--host", "127.0.0.1", "--port", "8765"]
    assert ctl._is_this_server(_FakeProcess(ours), 8765)
    assert not ctl._is_this_server(_FakeProcess(ours), 8000)
    other_copy = ours[:5] + [str(ctl.ROOT) + "_copy"] + ours[6:]
    assert not ctl._is_this_server(_FakeProcess(other_copy), 8765)
    users_backend = ["python.exe", "-m", "uvicorn", "oncoscope.api.main:app", "--port", "8000"]
    assert not ctl._is_this_server(_FakeProcess(users_backend), 8000)
    assert not ctl._is_this_server(_FakeProcess(["notepad.exe"]), 8765)


def test_demo_environment_uses_its_own_database_and_no_key(monkeypatch):
    ctl = _democtl()
    monkeypatch.setenv("ONCOSCOPE_API_KEY", "should-not-leak")
    monkeypatch.setenv("ONCOSCOPE_DB_PATH", "C:/elsewhere/oncoscope.db")
    monkeypatch.setenv("ONCOSCOPE_MAX_PENDING_JOBS", "2")
    env = ctl.server_environment(8765)
    assert env["ONCOSCOPE_DB_PATH"] == str(ctl.DB_PATH) and Path(env["ONCOSCOPE_DB_PATH"]).is_relative_to(ctl.DEMO_DATA)
    assert env["ONCOSCOPE_STORAGE_ROOT"] == str(ctl.STORAGE_ROOT)
    assert env["ONCOSCOPE_FRONTEND_DIST"] == str(ctl.FRONTEND_DIST)
    assert "ONCOSCOPE_API_KEY" not in env
    assert env["ONCOSCOPE_MAX_PENDING_JOBS"] == "2"  # an operator's own setting wins
    assert env["ONCOSCOPE_MAX_CONCURRENT_INFERENCE"] == "1"


def test_demo_refuses_a_database_outside_demo_data():
    ctl = _democtl()
    with pytest.raises(SystemExit):
        ctl.initialise_database({"ONCOSCOPE_DB_PATH": str(REPO / "data" / "app_storage" / "oncoscope.db"), "ONCOSCOPE_STORAGE_ROOT": "x"})


def test_remote_api_base_in_a_build_is_detected():
    ctl = _democtl()
    assert ctl.REMOTE_API_BASE.findall('const a="https://research-demo.invalid/api/v1".trim()') == ["https://research-demo.invalid/api/v1"]
    assert ctl.REMOTE_API_BASE.findall('const a="/api/v1".trim();b="https://react.dev/errors/"') == []


def test_machine_paths_fail_the_build_except_recorded_research_provenance(tmp_path):
    spec = importlib.util.spec_from_file_location("build_portable_demo", REPO / "scripts" / "build_portable_demo.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    if builder.ROOT.is_relative_to(Path.home()):
        pytest.skip("a project inside the home folder fails on the home rule, as it should")
    project = json.dumps(str(builder.ROOT / "data" / "x.pt"))  # JSON-escaped, as the artifacts store it
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "run.json").write_text('{"checkpoint_path": ' + project + "}")
    (tmp_path / "artifacts" / "clean.json").write_text('{"dice": 0.16}')
    assert builder.check_no_machine_paths(tmp_path) == ["artifacts/run.json"]
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.py").write_text(f"ROOT = {str(builder.ROOT).replace(chr(92), '/')!r}\n")
    with pytest.raises(SystemExit, match="scripts/tool.py: the project folder"):
        builder.check_no_machine_paths(tmp_path)
    (tmp_path / "scripts" / "tool.py").unlink()
    (tmp_path / "artifacts" / "home.json").write_text(json.dumps({"log": str(Path.home() / "run.log")}))
    with pytest.raises(SystemExit, match="artifacts/home.json: the home folder"):
        builder.check_no_machine_paths(tmp_path)


def test_demo_manifests_point_at_committed_files():
    spec = json.loads((REPO / "configs" / "demo_bundle.json").read_text(encoding="utf-8"))
    protocol = json.loads((REPO / "configs" / "spatial_refinement_protocol_v2.json").read_text(encoding="utf-8"))["model"]
    assert spec["checkpoints"] == {protocol["student"]: protocol["student_sha256"], protocol["lesion_head"]: protocol["lesion_head_sha256"]}
    experiments = json.loads((REPO / "configs" / "demo_research_experiments.json").read_text(encoding="utf-8"))["experiments"]
    for entry in experiments:
        path = entry.get("artifact") or entry["results_json_path"]
        assert path.startswith("artifacts/") and path.endswith(".json")
