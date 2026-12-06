"""Protocol v2 of the spatial-refinement experiment (confirmatory test of
foreground masking): everything that can be checked without the held-out
patients' data, which the confirm phase reads only once."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from oncoscope.evaluation.metrics import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
V1_PATH = ROOT / "configs" / "spatial_refinement_protocol.json"
V2_PATH = ROOT / "configs" / "spatial_refinement_protocol_v2.json"
SPLIT_PATH = ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json"

_spec = importlib.util.spec_from_file_location("run_spatial_refinement_evaluation", ROOT / "scripts" / "run_spatial_refinement_evaluation.py")
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_v2_patients_are_every_test_patient_v1_did_not_use():
    v1, v2, split = _load(V1_PATH), _load(V2_PATH), _load(SPLIT_PATH)["split"]
    patients = evaluation.check_v2_patients(v2)
    assert patients == v2["patients"]["list"] and len(patients) == 26
    assert set(patients) | set(v1["test"]["patients"]) == set(split["test"])
    used_before = set(v1["test"]["patients"]) | set(v1["validation"]["patients"]) | set(split["train"]) | set(split["val"])
    assert not set(patients) & used_before


def test_v2_patient_check_rejects_a_list_that_differs_from_the_split():
    v2 = _load(V2_PATH)
    v2["patients"]["list"] = v2["patients"]["list"][1:] + ["BraTS-MET-00090-000"]  # a validation patient swapped in
    with pytest.raises(SystemExit):
        evaluation.check_v2_patients(v2)


def test_v2_keeps_v1_model_conditions_and_configuration_b():
    v1, v2 = _load(V1_PATH), _load(V2_PATH)
    assert v2["model"] == v1["model"] and v2["conditions"] == v1["conditions"] and v2["split"] == v1["split"]
    assert v2["configurations"] == {"A": v1["configurations"]["A"], "B": v1["configurations"]["B"]}
    assert evaluation.canonical_json_sha256(V1_PATH) == v2["relation_to_v1"]["protocol_v1_canonical_sha256"]


def _rows(differences: dict) -> list[dict]:
    """Rows for configuration A (value 0) and B (value = the difference) per (patient, condition)."""
    rows = []
    for (patient, condition), d in differences.items():
        rows.append({"patient": patient, "condition": condition, "config": "A", "x": 0.0})
        rows.append({"patient": patient, "condition": condition, "config": "B", "x": d})
    return rows


def test_patient_cluster_bootstrap_skips_undefined_differences():
    differences = {("p1", "complete"): 1.0, ("p1", "missing_T1Gd"): 1.0, ("p2", "complete"): 1.0, ("p2", "missing_T1Gd"): float("nan")}
    out = evaluation.patient_cluster_bootstrap(_rows(differences), "A", "B", "x", n_boot=200, seed=0)
    assert out["mean_diff"] == out["ci_low"] == out["ci_high"] == 1.0
    assert (out["n_patients"], out["n_cases"], out["n_boot"]) == (2, 3, 200)


def test_patient_cluster_bootstrap_accounts_for_a_patients_two_cases():
    # Each patient's two conditions share one difference: there are 6 independent values,
    # not 12. Resampling cases treats them as 12 and gives a narrower interval.
    values = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    differences = {(f"p{i}", c): v for i, v in enumerate(values) for c in ("complete", "missing_T1Gd")}
    by_patient = evaluation.patient_cluster_bootstrap(_rows(differences), "A", "B", "x", n_boot=2000, seed=42)
    cases = sorted(differences)
    by_case = paired_bootstrap_ci([0.0] * len(cases), [differences[k] for k in cases], n_boot=2000, seed=42)
    assert by_patient["mean_diff"] == pytest.approx(by_case["mean_diff"]) == pytest.approx(0.5)
    assert by_patient["ci_high"] - by_patient["ci_low"] > 1.2 * (by_case["ci_high"] - by_case["ci_low"])


def _stats(mean: float, low: float, high: float) -> dict:
    return {"mean_diff": mean, "ci_low": low, "ci_high": high}


@pytest.mark.parametrize("dice, fp, lost, expected", [
    (_stats(0.001, 0.0005, 0.002), _stats(-600, -900, -300), [], "supported"),
    (_stats(0.001, 0.0005, 0.002), _stats(-600, -900, -300), [{"patient": "p", "condition": "complete"}], "not supported"),
    (_stats(0.001, -0.0001, 0.002), _stats(-600, -900, -300), [], "descriptive only"),
    (_stats(0.001, 0.0005, 0.002), _stats(-600, -900, 20), [], "descriptive only"),
    (_stats(-0.001, -0.002, -0.0005), _stats(-600, -900, -300), [], "not supported"),
    (_stats(0.0, 0.0, 0.0), _stats(0.0, 0.0, 0.0), [], "not supported"),
])
def test_verdict_rule_shared_by_both_protocols(dice, fp, lost, expected):
    assert evaluation.verdict({"class_mean_dice": dice, "WT_fp_volume_mm3": fp, "lost_lesions": lost}) == expected


def test_confirm_refuses_to_run_twice(tmp_path, monkeypatch):
    out_dir = tmp_path / "confirmatory_v2"
    out_dir.mkdir()
    (out_dir / "summary.json").write_text("{}")
    monkeypatch.setattr(evaluation, "OUT_DIR_V2", out_dir)
    with pytest.raises(SystemExit, match="runs once"):
        evaluation.run_confirm(None)
