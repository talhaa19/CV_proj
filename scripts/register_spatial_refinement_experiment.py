"""Registers the spatial-refinement experiment with a running OncoScope
backend, through its own API (POST /api/v1/research/experiments), once.

    python scripts/register_spatial_refinement_experiment.py [--base-url http://127.0.0.1:8000]

Sends X-API-Key from the ONCOSCOPE_API_KEY environment variable when it is
set, so run it in the shell that holds the key. Does nothing if an
experiment with the same name is already registered.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = "artifacts/spatial_refinement/experiment_artifact.json"
NAME = "Validation-calibrated spatial refinement for false-positive reduction in AdaMM"


def _call(method: str, url: str, body: dict | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if os.environ.get("ONCOSCOPE_API_KEY"):
        headers["X-API-Key"] = os.environ["ONCOSCOPE_API_KEY"]
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=30) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    artifact = json.loads((ROOT / ARTIFACT).read_text())
    base = args.base_url.rstrip("/")
    existing = _call("GET", f"{base}/api/v1/research/experiments?limit=500")["experiments"]
    match = next((e for e in existing if e["name"] == NAME), None)
    if match:
        print(f"Already registered: {match['id']}")
        return
    created = _call("POST", f"{base}/api/v1/research/experiments", {
        "name": NAME,
        "description": artifact["description"],
        "results_json_path": ARTIFACT,
    })
    print(f"Registered {created['id']} -> {ARTIFACT}")


if __name__ == "__main__":
    main()
