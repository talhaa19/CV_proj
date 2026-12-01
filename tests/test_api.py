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
    # M2-B acquired a pretrained reference checkpoint (see
    # docs/research/checkpoint_acquisition_m2b.md) -- trained_models is no
    # longer always empty, but it must never contain a faithful-VAE claim.
    assert "Myronenko" in body["baseline_reference"]
    assert "VAE regularization NOT reproduced" in body["baseline_reference"]
    for m in body["trained_models"]:
        assert m["classification"] == "pretrained_reference_model"


def test_dataset_summary_handles_missing_manifest():
    r = client.get("/dataset-summary")
    assert r.status_code == 200
    body = r.json()
    assert body.get("status") == "not_available" or "patient_count" in body
