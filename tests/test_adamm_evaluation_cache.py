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
