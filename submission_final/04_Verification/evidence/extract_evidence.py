"""Recompute the numbers quoted in the OncoScope 3D report and slides.

Every value comes from a committed artifact (CSV, JSON or manifest); nothing
is typed in by hand. Run from the repository root with the project venv:

    .venv\\Scripts\\python.exe submission_final\\04_Verification\\evidence\\extract_evidence.py

Writes evidence_values.json next to this file and prints the checks.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts"
OUT = Path(__file__).resolve().parent / "evidence_values.json"
CLASSES = ("NET", "ED", "ET")


def num(x):
    """Float value, or None for NaN, inf and blanks (undefined metrics)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mean_defined(values):
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


ev: dict = {}
checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


# --- repository revision and the commits the paper cites -------------------
ev["repo"] = {"head": git("rev-parse", "HEAD"),
              "branch": git("branch", "--show-current")}
cited = ["77a8230", "ed64a96", "f952026", "61b6c78", "bef000a", "8066ac0",
         "698efbe", "2cdfa10", "2ec0a1c", "ef08e09", "91fa27f", "d2bd26d"]
ev["commits"] = {}
for c in cited:
    full, when, subject = git("log", "-1", "--format=%H|%cI|%s", c).split("|", 2)
    ev["commits"][c] = {"sha": full, "committed": when, "subject": subject}

# --- dataset and split ------------------------------------------------------
dsv = load(ART / "adamm_cpu" / "dataset_validation_summary.json")
spl = load(ROOT / "data" / "manifests" / "pretreat_metstobrain_masks_splits.json")
split = spl["split"]
train, val, test = (sorted(split[k]) for k in ("train", "val", "test"))
check("200 patients valid", dsv["n_patients_valid"] == 200 and dsv["n_patients_failed"] == 0)
check("2002/2002 integrity checks", dsv["n_checks_run"] == 2002 and dsv["n_checks_failed"] == 0)
check("split 137/24/39", (len(train), len(val), len(test)) == (137, 24, 39))
check("split sets disjoint", not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test)))
check("split hash matches validation summary", spl["hash"] == dsv["split_hash"])

v1_test = load(ART / "spatial_refinement" / "test_summary.json")
v2 = load(ART / "spatial_refinement" / "confirmatory_v2" / "summary.json")
v1_ids, v2_ids = set(v1_test["test_patients"]), set(v2["patients"])
check("v1 cohort = 13 test patients", len(v1_ids) == 13 and v1_ids <= set(test))
check("v2 cohort = 26 test patients", len(v2_ids) == 26 and v2_ids <= set(test))
check("v1 and v2 cohorts disjoint", not (v1_ids & v2_ids))
check("v1 + v2 cohorts = whole test split", (v1_ids | v2_ids) == set(test))
ev["dataset"] = {
    "n_patients": dsv["n_patients_valid"], "checks": [dsv["n_checks_run"], dsv["n_checks_failed"]],
    "labels_observed": dsv["label_taxonomy_observed"],
    "split_counts": [len(train), len(val), len(test)], "split_hash": spl["hash"],
    "split_method": spl["method"], "manifest_sha256": dsv["manifest_sha256"],
    "v1_test_patients": sorted(v1_ids), "v2_test_patients": sorted(v2_ids),
}

# --- training ---------------------------------------------------------------
t_hist = rows(ART / "adamm_cpu" / "teacher_training_history.csv")
# Row 0 is the 1-epoch probe run ("Teacher: 1 probe epoch took 10.6 min" in
# training.log; docs/handoff/ADAMM_TRAINING_AUDIT.md). The real run follows.
probe, teacher = t_hist[0], t_hist[1:]
check("teacher: 11 genuine epochs 0..10", [int(r["epoch"]) for r in teacher] == list(range(11)))
s_hist = rows(ART / "adamm_cpu" / "student_corrected_training_history.csv")
check("student: 16 corrected epochs 0..15", [int(r["epoch"]) for r in s_hist] == list(range(16)))
best_s = max(s_hist, key=lambda r: float(r["val_dice"]))
tsum = load(ART / "adamm_cpu" / "training_summary_corrected.json")
usage = load(ART / "adamm_cpu" / "adapter_usage_counts_corrected.json")
counts = usage["usage_counts"]
check("adapter usage covers 15 combinations", len(counts) == 15)
check("adapter usage = 137 x 16 draws", sum(counts.values()) == 137 * 16)
ev["training"] = {
    "teacher_probe_row": {k: num(probe[k]) for k in ("seconds_per_epoch", "train_loss", "val_loss")},
    "teacher": {"epochs": len(teacher),
                "train_loss_first_last": [num(teacher[0]["train_loss"]), num(teacher[-1]["train_loss"])],
                "val_loss_first_last": [num(teacher[0]["val_loss"]), num(teacher[-1]["val_loss"])],
                "best_val_loss": min(num(r["val_loss"]) for r in teacher),
                "sec_per_epoch_min_max": [min(num(r["seconds_per_epoch"]) for r in teacher),
                                          max(num(r["seconds_per_epoch"]) for r in teacher)],
                "updates_per_epoch": int(teacher[0]["optimizer_updates"])},
    "student": {"epochs": len(s_hist),
                "train_loss_first_last": [num(s_hist[0]["train_loss"]), num(s_hist[-1]["train_loss"])],
                "val_dice_first": num(s_hist[0]["val_dice"]),
                "best_val_dice": num(best_s["val_dice"]), "best_epoch_index": int(best_s["epoch"]),
                "best_epoch_per_class": {c: num(best_s[f"val_dice_{c}"]) for c in CLASSES},
                "sec_per_epoch_min_max": [min(num(r["seconds_per_epoch"]) for r in s_hist),
                                          max(num(r["seconds_per_epoch"]) for r in s_hist)]},
    "summary_corrected": tsum,
    "adapter_usage": {"min": min(counts.values()), "max": max(counts.values()),
                      "total": sum(counts.values())},
}

# --- baseline evaluation: 8 validation patients x 15 conditions -------------
s_rows = rows(ART / "adamm_cpu" / "student_val_results.csv")
t_rows = rows(ART / "adamm_cpu" / "teacher_val_results.csv")
evs = load(ART / "adamm_cpu" / "evaluation_summary.json")
by_cond = defaultdict(list)
for r in s_rows:
    by_cond[r["condition"]].append(r)
check("student: 15 conditions", len(by_cond) == 15)
check("student: 8 patients per condition", all(len(v) == 8 for v in by_cond.values()))
check("student: 120 observations", len(s_rows) == 120)
check("teacher: 8 complete-input cases", len(t_rows) == 8 and {r["condition"] for r in t_rows} == {"complete"})
check("evaluated patients = first 8 validation patients", sorted(evs["val_patient_ids"]) == sorted(val[:8]))
check("one checkpoint for all student rows", len({r["checkpoint_sha256"] for r in s_rows}) == 1)
student_table = {}
for cond, rs in by_cond.items():
    entry = {"n_present": int(rs[0]["n_present_modalities"]),
             "latency_s": mean_defined(num(r["latency_s"]) for r in rs)[0]}
    for c in CLASSES:
        m, n = mean_defined(num(r[f"{c}_dice"]) for r in rs)
        entry[c] = m
        entry[f"{c}_n_defined"] = n
        ref = evs["student_by_condition"][cond][f"{c}_dice_mean"]
        check(f"student {cond} {c} matches evaluation_summary",
              (m is None and (ref is None or (isinstance(ref, float) and math.isnan(ref))))
              or (m is not None and abs(m - ref) < 1e-12))
    student_table[cond] = entry
teacher_entry = {}
for c in CLASSES:
    m, n = mean_defined(num(r[f"{c}_dice"]) for r in t_rows)
    teacher_entry[c], teacher_entry[f"{c}_n_defined"] = m, n
teacher_entry["latency_s"] = mean_defined(num(r["latency_s"]) for r in t_rows)[0]
cmp_json = load(ART / "adamm_cpu" / "teacher_vs_student_comparison.json")
for c in CLASSES:
    check(f"teacher {c} matches comparison json",
          abs(teacher_entry[c] - cmp_json["per_region"][c]["teacher_dice_mean"]) < 1e-12)
    check(f"student {c} matches comparison json",
          abs(student_table["complete"][c] - cmp_json["per_region"][c]["student_dice_mean"]) < 1e-12)
comp = student_table["complete"]
student_macro = sum(comp[c] for c in CLASSES) / 3
teacher_macro = sum(teacher_entry[c] for c in CLASSES) / 3
# NET prevalence: the student never predicts NET, so its NET Dice is 0 when the
# patient has NET and undefined (both masks empty) when the patient has none.
net_rows = [r for r in by_cond["complete"]]
net_fp_total = sum(num(r["NET_fp_volume_mm3"]) or 0 for r in s_rows)
net_patients = [(r["patient"], num(r["NET_fn_volume_mm3"])) for r in net_rows if num(r["NET_dice"]) is not None]
lat = [e["latency_s"] for e in student_table.values()]
ev["baseline"] = {
    "student_by_condition": student_table, "teacher_complete": teacher_entry,
    "student_complete_macro": student_macro, "teacher_complete_macro": teacher_macro,
    "student_net_fp_volume_total_mm3": net_fp_total,
    "patients_with_net_gt_complete": net_patients,
    "student_latency_condition_means_min_max": [min(lat), max(lat)],
    "checkpoint_sha256": s_rows[0]["checkpoint_sha256"],
    "demo_sample_00090_complete": {k: by_cond["complete"][0][k] for k in
                                   ("patient", "ED_dice", "ED_fp_volume_mm3", "ED_fn_volume_mm3",
                                    "ET_dice", "ET_fn_volume_mm3", "NET_dice")},
}
sel = load(ART / "adamm_cpu" / "selection_eval_student_best.json")["student_by_condition"]["complete"]
sel_last = load(ART / "adamm_cpu" / "selection_eval_student_last.json")["student_by_condition"]["complete"]
ev["selection"] = {
    "n_patients": load(ART / "adamm_cpu" / "selection_eval_student_best.json")["n_val_patients"],
    "best": {c: sel[f"{c}_dice_mean"] for c in CLASSES},
    "best_macro": sum(sel[f"{c}_dice_mean"] for c in CLASSES) / 3,
    "last": {c: sel_last[f"{c}_dice_mean"] for c in CLASSES},
    "last_macro": sum(sel_last[f"{c}_dice_mean"] for c in CLASSES) / 3,
    "best_net_undefined": sel["NET_dice_n_undefined_or_infinite"],
}

# --- spatial refinement v1 --------------------------------------------------
v1_val = load(ART / "spatial_refinement" / "validation_summary.json")
sel_cfg = load(ROOT / "configs" / "spatial_refinement_selected.json")


def cfg_all(summary, name):
    a = summary["by_config"][name]["all"]
    out = {k: a[f"{k}_mean"] for k in ("class_mean_dice", "WT_dice", "WT_fp_volume_mm3",
                                       "WT_fn_volume_mm3", "WT_hd95_mm", "WT_lesion_recall")
           if f"{k}_mean" in a}
    out["matched_lesions"] = summary["by_config"][name].get("matched_gt_lesions_total")
    out["gt_lesions"] = summary["by_config"][name].get("gt_lesions_total")
    return out


ev["v1"] = {
    "protocol_sha256": v1_test["protocol_canonical_sha256"], "selected": v1_test["selected"],
    "frozen_selection_file": {k: sel_cfg[k] for k in sel_cfg if k in ("selected", "frozen_at", "test_verdict")},
    "validation": {"n_patients": v1_val["n_patients"], "n_cases": v1_val["n_cases"],
                   "configs": {n: cfg_all(v1_val, n) for n in v1_val["by_config"]},
                   "selection_trace": v1_val["selection_trace"]},
    "test": {"n_cases": v1_test["n_cases"],
             "configs": {n: cfg_all(v1_test, n) for n in v1_test["by_config"]},
             "C_vs_A": v1_test["paired_comparisons"]["C_core50_edema250_vs_A"],
             "B_vs_A": v1_test["paired_comparisons"]["B_vs_A"],
             "verdict": v1_test["verdict"]},
    "lost_lesions_file": load(ART / "spatial_refinement" / "lost_lesions.json"),
}
check("v1 selected = C_core50_edema250", v1_test["selected"] == "C_core50_edema250")
check("v1 lesions 56 -> 45 of 178",
      (ev["v1"]["test"]["configs"]["A"]["matched_lesions"], ev["v1"]["test"]["configs"]["C_core50_edema250"]["matched_lesions"],
       ev["v1"]["test"]["configs"]["A"]["gt_lesions"]) == (56, 45, 178))
check("v1 verdict not supported", v1_test["verdict"] == "not supported")

# --- spatial refinement v2 --------------------------------------------------
v2_cases = rows(ART / "spatial_refinement" / "confirmatory_v2" / "per_case.csv")
a_fp = [num(r["WT_fp_volume_mm3"]) for r in v2_cases if r["config"] == "A"]
b_removed = [num(r["removed_outside_foreground_voxels"]) or 0 for r in v2_cases if r["config"] == "B"]
ev["v2"] = {
    "protocol_sha256": v2["protocol_canonical_sha256"], "preregistration": v2["preregistration"],
    "run": [v2["run_started_at"], v2["run_finished_at"]], "n_cases": v2["n_cases"],
    "configs": {n: cfg_all(v2, n) for n in v2["by_config"]},
    "primary": v2["primary_patient_cluster_bootstrap"],
    "by_condition": v2["primary_by_condition"],
    "secondary_case_level": {k: v for k, v in v2["secondary_case_level_bootstrap"].items() if k != "lost_lesions"},
    "lesion_constraint": v2["lesion_constraint"],
    "cases_where_B_removed_nothing": v2["cases_where_B_removed_nothing"],
    "verdict": v2["verdict"],
    "A_mean_WT_fp_mm3_from_csv": sum(a_fp) / len(a_fp),
    "B_mean_removed_outside_foreground_voxels": sum(b_removed) / len(b_removed),
}
p = v2["primary_patient_cluster_bootstrap"]
check("v2 bootstrap 10000 resamples seed 42 over 26 patients / 52 cases",
      all(p[k]["n_boot"] == 10000 and p[k]["seed"] == 42 and p[k]["n_patients"] == 26
          and p[k]["n_cases"] == 52 for k in p))
check("v2 lesions 100 -> 100 of 326",
      (ev["v2"]["configs"]["A"]["matched_lesions"], ev["v2"]["configs"]["B"]["matched_lesions"],
       ev["v2"]["configs"]["A"]["gt_lesions"]) == (100, 100, 326))
check("v2 no case lost a lesion", v2["lesion_constraint"]["holds"] and not v2["lesion_constraint"]["cases_losing_lesions"])
check("v2 verdict supported", v2["verdict"] == "supported")
check("v2 protocol commit is 698efbe", v2["preregistration"]["protocol_commit"].startswith("698efbe"))
ev["v2"]["fp_share_removed"] = -p["WT_fp_volume_mm3"]["mean_diff"] / ev["v2"]["A_mean_WT_fp_mm3_from_csv"]

# --- latency and feasibility ----------------------------------------------------
ev["compute"] = {
    "feasibility_probe": load(ART / "adamm_cpu" / "feasibility_probe.json"),
    "patch_benchmark": [{k: r[k] for k in ("patch_size", "mean_step_seconds", "rss_after_mb")}
                        for r in load(ART / "adamm_cpu" / "real_data_benchmark.json")["results"]],
    "v1_refinement_latency_s_mean": mean_defined(num(r["refinement_latency_s"])
                                                 for r in rows(ART / "spatial_refinement" / "test_per_case.csv")
                                                 if r["config"] != "A")[0],
    "v2_refinement_latency_s_mean": mean_defined(num(r["refinement_latency_s"]) for r in v2_cases
                                                 if r["config"] == "B")[0],
    "v2_inference_latency_s_mean": mean_defined(num(r["inference_latency_s"]) for r in v2_cases
                                                if r["config"] == "A")[0],
    "http_verification": load(ART / "adamm_cpu" / "http_inference_verification_result.json"),
}

OUT.write_text(json.dumps(ev, indent=1, default=str), encoding="utf-8")
failed = [n for n, ok in checks if not ok]
print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
for n in failed:
    print("FAILED:", n)
b = ev["baseline"]
print("student complete:", {c: round(comp[c], 4) for c in CLASSES}, "macro", round(student_macro, 4))
print("teacher complete:", {c: round(teacher_entry[c], 4) for c in CLASSES}, "macro", round(teacher_macro, 4))
print("NET defined (complete):", {c: comp[f'{c}_n_defined'] for c in CLASSES}, "patients with NET:", net_patients)
print("student NET FP volume total (all 120 rows):", net_fp_total)
print("selection best:", {k: round(v, 4) for k, v in ev["selection"]["best"].items()},
      "macro", round(ev["selection"]["best_macro"], 4), "| last macro", round(ev["selection"]["last_macro"], 4))
print("student latency range:", [round(x, 2) for x in b["student_latency_condition_means_min_max"]],
      "teacher:", round(teacher_entry["latency_s"], 2))
print("teacher:", ev["training"]["teacher"])
print("student:", ev["training"]["student"])
print("usage:", ev["training"]["adapter_usage"])
print("v1 val configs:", {n: (round(c["class_mean_dice"], 4), round(c["WT_fp_volume_mm3"]), c["matched_lesions"])
                          for n, c in ev["v1"]["validation"]["configs"].items()})
print("v1 test configs:", {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                           for n, c in ev["v1"]["test"]["configs"].items()})
print("v2 configs:", {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                      for n, c in ev["v2"]["configs"].items()})
print("v2 fp share removed:", round(ev["v2"]["fp_share_removed"], 4),
      "| A mean WT FP mm3:", round(ev["v2"]["A_mean_WT_fp_mm3_from_csv"], 1))
print("compute:", {k: v for k, v in ev["compute"].items() if k not in ("feasibility_probe", "http_verification")})
print("probe:", json.dumps(ev["compute"]["feasibility_probe"])[:600])
print("http:", json.dumps(ev["compute"]["http_verification"]))
