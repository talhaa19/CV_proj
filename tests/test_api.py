"""Tests for the FastAPI app using TestClient -- no network, no model inference."""
from __future__ import annotations

from fastapi.testclient import TestClient

from oncoscope.api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_model_registry():
    r = client.get("/model-registry")
    assert r.status_code == 200
    body = r.json()
    # Research realignment (2026-12-05): AdaMM is now primary_methodology; the
    # Myronenko/M3AE picks moved to legacy_reference_models, but the integrity
    # disclosure (VAE regularization NOT reproduced by the acquired checkpoint)
    # must survive the restructuring, not be silently dropped.
    assert "AdaMM" in body["primary_methodology"]["paper"]
    assert body["primary_methodology"]["instructor_approved"] is True
    assert "Myronenko" in body["legacy_reference_models"]
    assert "VAE regularization NOT reproduced" in body["legacy_reference_models"]
    for m in body["trained_models"]:
        assert m["classification"] == "pretrained_reference_model"


def test_dataset_summary_handles_missing_manifest():
    r = client.get("/dataset-summary")
    assert r.status_code == 200
    body = r.json()
    assert body.get("status") == "not_available" or "patient_count" in body
