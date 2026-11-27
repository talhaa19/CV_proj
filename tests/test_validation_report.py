"""Tests for integrity-report aggregation. Synthetic CheckResult objects --
tests the AGGREGATION logic, not any real dataset.
"""
from __future__ import annotations

import json

from oncoscope.validation.checks import CheckResult
from oncoscope.validation.report import save_report, summarize


def test_summarize_counts_pass_and_fail_per_check():
    results = [
        CheckResult("label_integrity", "p001", True, ""),
        CheckResult("label_integrity", "p002", False, "invalid=99"),
        CheckResult("nonfinite_values", "p001", True, ""),
    ]
    report = summarize(results)
    assert report["total_checks"] == 3
    assert report["total_failed"] == 1
    assert report["by_check"]["label_integrity"] == {"passed": 1, "failed": 1}
    assert report["by_check"]["nonfinite_values"] == {"passed": 1, "failed": 0}


def test_summarize_never_drops_a_failure():
    results = [CheckResult("x", f"p{i:03d}", i % 2 == 0, "") for i in range(10)]
    report = summarize(results)
    assert report["total_failed"] == 5
    assert len(report["failures"]) == 5
    expected_ids = {f"p{i:03d}" for i in range(1, 10, 2)}
    assert {f["patient_id"] for f in report["failures"]} == expected_ids


def test_save_report_writes_valid_json(tmp_path):
    results = [CheckResult("x", "p001", False, "boom")]
    path = tmp_path / "report.json"
    report = save_report(results, path)
    assert path.exists()
    assert json.loads(path.read_text()) == report
