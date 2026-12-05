"""One-off verification (2026-12-05, CSV integrity recovery, item 13):
confirms evaluation_summary.json's per-condition aggregates (written by the
live run directly from its in-memory rows list, before the CSV-writer's
header corruption could affect it) match what re-aggregating the repaired,
deduplicated student_val_results.csv produces independently. latency_s is
excluded (real wall-clock timing noise, not a segmentation metric)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oncoscope.evaluation.metrics import aggregate_metric_rows

ARTIFACT_DIR = ROOT / "artifacts" / "adamm_cpu"

with open(ARTIFACT_DIR / "student_val_results.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    for k, v in r.items():
        if k not in ("patient", "condition", "checkpoint_sha256", "inference_config_key"):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass

metric_keys = [k for k in rows[0].keys() if k not in ("patient", "condition", "checkpoint_sha256", "inference_config_key")]
conditions = sorted({r["condition"] for r in rows})
recomputed = {cond: aggregate_metric_rows([r for r in rows if r["condition"] == cond], numeric_keys=metric_keys) for cond in conditions}

existing = json.loads((ARTIFACT_DIR / "evaluation_summary.json").read_text())["student_by_condition"]


def close(a, b) -> bool:
    if a == b:
        return True
    if isinstance(a, float) and isinstance(b, float):
        if a != a and b != b:  # both NaN
            return True
        return abs(a - b) < 1e-6
    return False


mismatches = []
for cond in recomputed:
    for k, a in recomputed[cond].items():
        if k.startswith("latency_s"):
            continue
        b = existing.get(cond, {}).get(k)
        if not close(a, b):
            mismatches.append((cond, k, a, b))

print(f"conditions checked: {len(recomputed)}; metric keys per condition: {len(metric_keys)}")
print(f"mismatches: {len(mismatches)}")
for m in mismatches[:20]:
    print("  ", m)
