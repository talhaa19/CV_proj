"""Registers the spatial-refinement experiments with a running OncoScope
backend, through its own API (POST /api/v1/research/experiments): protocol
v1 (validation-calibrated refinement) and, once its results exist, protocol
v2 (the confirmatory test of foreground masking).

    python scripts/register_spatial_refinement_experiment.py [--base-url http://127.0.0.1:8000]

Sends X-API-Key from the ONCOSCOPE_API_KEY environment variable when it is
set, so run it in the shell that holds the key. An experiment whose name is
already registered is left alone, so running it twice is safe.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = (
    "artifacts/spatial_refinement/experiment_artifact.json",
    "artifacts/spatial_refinement/confirmatory_v2/experiment_artifact.json",
)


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
    base = args.base_url.rstrip("/")
    existing = {e["name"]: e for e in _call("GET", f"{base}/api/v1/research/experiments?limit=500")["experiments"]}
    for rel in ARTIFACTS:
        path = ROOT / rel
        if not path.exists():
            print(f"Skipped {rel}: no results yet")
            continue
        artifact = json.loads(path.read_text())
        name = artifact["experiment"]
        if name in existing:
            print(f"Already registered: {existing[name]['id']} ({name})")
            continue
        created = _call("POST", f"{base}/api/v1/research/experiments", {
            "name": name,
            "description": artifact["description"],
            "results_json_path": rel,
        })
        print(f"Registered {created['id']} -> {rel}")


if __name__ == "__main__":
    main()
