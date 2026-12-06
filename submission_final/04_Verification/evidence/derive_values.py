"""Values the report derives from artifacts (complements extract_evidence.py).

Each value is computed here from a committed artifact or the frozen model code,
never typed. Output: derived_values.json next to this script.

    .venv/Scripts/python.exe submission_final/04_Verification/evidence/derive_values.py
"""
import csv
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ev = json.loads((HERE / "evidence_values.json").read_text())
out = {}

# LGRM presence probabilities in the cached inference metadata (47 patients x 2 conditions)
side = sorted(glob.glob(str(ROOT / "data/processed/spatial_refinement_cache/*.json")))
probs = [json.loads(Path(f).read_text())["presence_probabilities"] for f in side]
out["gate_presence"] = {
    "n_cases": len(probs),
    **{c: {"min": min(p[i] for p in probs), "max": max(p[i] for p in probs),
           "n_open": sum(p[i] > 0.5 for p in probs)} for i, c in enumerate(("NET", "ED", "ET"))},
}

# Parameter counts of the frozen architecture (no weights are loaded or changed)
import sys
sys.path.insert(0, str(ROOT))
from oncoscope.models.adamm import model as M  # noqa: E402

cfg = M.AdaMMConfig()
student, teacher = M.AdaMMStudent(cfg), M.AdaMMTeacher(cfg)
count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
children = {n: count(c) for n, c in student.named_children()}
per_adapter = children["adapter_bank"] / 15
out["parameters"] = {
    "student_total": count(student), "teacher_total": count(teacher), "student_children": children,
    "per_adapter": per_adapter, "student_total_M": count(student) / 1e6, "adapter_bank_M": children["adapter_bank"] / 1e6,
    "per_adapter_M": per_adapter / 1e6, "teacher_M": count(teacher) / 1e6,
    "active_per_forward_M": (count(student) - children["adapter_bank"] + per_adapter) / 1e6,
}

# Training time
def hours(path, skip_first=False):
    rows = list(csv.DictReader(open(path)))
    rows = rows[1:] if skip_first else rows
    return sum(float(r["seconds_per_epoch"]) for r in rows) / 3600

th = hours(ART / "adamm_cpu/teacher_training_history.csv", skip_first=True)
sh = hours(ART / "adamm_cpu/student_corrected_training_history.csv")
out["training_hours"] = {"teacher": th, "student": sh, "total": th + sh}
usage = ev["training"]["adapter_usage"]
out["adapter_share_of_updates"] = usage["min"] / usage["total"]

# 15-combination summary
by = ev["baseline"]["student_by_condition"]
macros = {c: (r["NET"] + r["ED"] + r["ET"]) / 3 for c, r in by.items()}
flair = lambda c: c == "complete" or "FLAIR" not in c.removeprefix("missing_").split("_")  # noqa: E731
t1gd = lambda c: c == "complete" or "T1Gd" not in c.removeprefix("missing_").split("_")  # noqa: E731
out["combinations"] = {
    "mean_of_class_means": sum(macros.values()) / len(macros),
    "ED_min_with_FLAIR": min(r["ED"] for c, r in by.items() if flair(c)),
    "ED_max_without_FLAIR": max(r["ED"] for c, r in by.items() if not flair(c)),
    "ET_max_without_T1Gd": max(r["ET"] for c, r in by.items() if not t1gd(c)),
    "n_without_T1Gd": sum(not t1gd(c) for c in by),
}

# Compute probe at the paper's input size
probe = [r for r in ev["compute"]["feasibility_probe"]["results"] if r["shape"] == [160, 192, 168]][0]
epoch_h = 137 * probe["total_s"] / 3600
out["paper_size_probe"] = {"step_s": probe["total_s"], "rss_after_forward_gb": probe["rss_after_forward_mb"] / 1000,
                           "epoch_hours_137": epoch_h, "days_for_1000_epochs": epoch_h * 1000 / 24}

# Protocol v2 interpretation values
v2 = json.loads((ART / "spatial_refinement/confirmatory_v2/summary.json").read_text())
A, B = v2["by_config"]["A"], v2["by_config"]["B"]
fp_a, fp_b = A["all"]["WT_fp_volume_mm3_mean"], B["all"]["WT_fp_volume_mm3_mean"]
out["v2"] = {
    "fp_share_removed_pct": 100 * (fp_a - fp_b) / fp_a,
    "fp_share_inside_foreground_pct": 100 * fp_b / fp_a,
    "dice_diff_percentage_points": 100 * v2["primary_patient_cluster_bootstrap"]["class_mean_dice"]["mean_diff"],
    "dice_diff_relative_pct": 100 * v2["primary_patient_cluster_bootstrap"]["class_mean_dice"]["mean_diff"]
                              / A["all"]["class_mean_dice_mean"],
    "pooled_lesion_detection_pct": 100 * A["matched_gt_lesions_total"] / A["gt_lesions_total"],
    "gt_lesions_per_case": A["gt_lesions_total"] / v2["n_cases"],
    "lesion_fp_components_per_case_A": A["all"]["WT_lesion_fp_mean"],
    "lesion_recall_per_case_mean_A": A["all"]["WT_lesion_recall_mean"],
}

# Protocol v1 lost-lesion audit
ll = json.loads((ART / "spatial_refinement/lost_lesions.json").read_text())
les = [l for c in ll["cases"] for l in c["lesions_overlapped_by_A_but_not_by_selected"]]
comps = [k["volume_mm3"] for l in les for k in l["covering_components"]]
out["v1_lost"] = {
    "cases": len(ll["cases"]), "lesions_listed": len(les),
    "matched_drop": sum(c["matched_lesions_A"] - c["matched_lesions_selected"] for c in ll["cases"]),
    "gt_volume_min": min(l["gt_volume_mm3"] for l in les), "gt_volume_max": max(l["gt_volume_mm3"] for l in les),
    "component_min": min(comps), "component_max": max(comps),
    "all_edema_only": all(k["kind"] == "edema_only" for l in les for k in l["covering_components"]),
    "any_outside_foreground_only": any(l["overlap_outside_foreground_only"] for l in les),
}

# Web jobs of the screenshot tour (portable build of d2bd26d), from the log capture_app.js wrote while capturing
tour = (HERE.parent / "app_tour/screens/capture_log.txt").read_text(encoding="utf-8")
lat = [float(x) for x in re.findall(r"latency ([\d.]+) s \(CPU\)", tour)]
ed = [int(x) for x in re.findall(r"ED (\d+) / ET", tour)]
out["app_tour"] = {"complete_latency_s": lat[0], "missing_T1Gd_latency_s": lat[1],
                   "complete_ED_voxels": ed[0], "missing_T1Gd_ED_voxels": ed[1]}

# Test-suite result of the last full run before d2bd26d (log copied into this folder)
log = (HERE / "pytest_full_run_before_d2bd26d.log").read_text(encoding="utf-8", errors="replace")
m = re.search(r"(\d+) passed, (\d+) skipped", log)
out["tests"] = {"passed": int(m.group(1)), "skipped": int(m.group(2))}

(HERE / "derived_values.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
