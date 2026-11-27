"""Aggregates CheckResult objects (from oncoscope.validation.checks) into a
structured integrity report -- counts per check, and the full list of
failures so anomalies can be investigated individually rather than silently
summarized away.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from oncoscope.validation.checks import CheckResult


def summarize(results: list[CheckResult]) -> dict:
    by_check: dict = defaultdict(lambda: {"passed": 0, "failed": 0})
    failures = []
    for r in results:
        bucket = by_check[r.check]
        if r.passed:
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1
            failures.append(asdict(r))
    return {
        "total_checks": len(results),
        "total_failed": len(failures),
        "by_check": dict(by_check),
        "failures": failures,  # never silently dropped -- every anomaly is listed
    }


def save_report(results: list[CheckResult], path: Path) -> dict:
    report = summarize(results)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report
