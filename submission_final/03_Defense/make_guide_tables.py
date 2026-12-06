"""Fill the generated tables of DEFENSE_GUIDE.md from the committed artifacts.

Everything between a `<!-- BEGIN:name -->` and `<!-- END:name -->` marker in
DEFENSE_GUIDE.md is rewritten by this script; nothing in those blocks is
typed by hand. Sources (the same ones the report's make_tables.py reads):

  submission_final/04_Verification/evidence/evidence_values.json
  artifacts/spatial_refinement/test_summary.json            protocol v1, test
  artifacts/spatial_refinement/lost_lesions.json            protocol v1, lost-lesion audit
  artifacts/spatial_refinement/confirmatory_v2/summary.json protocol v2

Run from the repository root with the project environment:

    .venv/Scripts/python.exe submission_final/03_Defense/make_guide_tables.py
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = Path(__file__).resolve().parent / "DEFENSE_GUIDE.md"
EV = json.loads((ROOT / "submission_final/04_Verification/evidence/evidence_values.json").read_text())
SR = ROOT / "artifacts/spatial_refinement"
V1 = json.loads((SR / "test_summary.json").read_text())
LOST = json.loads((SR / "lost_lesions.json").read_text())
V2 = json.loads((SR / "confirmatory_v2/summary.json").read_text())

MODS = ("T1", "T1Gd", "T2", "FLAIR")  # oncoscope/preprocessing/adamm_transforms.py PRETREAT_MODALITY_ORDER
SEL = "C_core50_edema250"  # configs/spatial_refinement_selected.json
KIND = {"edema_only": "oedema-only", "core": "core"}  # component kinds in lost_lesions.json, in the guide's spelling


def check(ok, claim):
    if not ok:
        raise SystemExit(f"the guide's text no longer matches the artifacts: {claim}")


def present(condition):
    if condition == "complete":
        return MODS
    missing = condition.removeprefix("missing_").split("_")
    return tuple(m for m in MODS if m not in missing)


def combination_id(p):
    # backbone.modality_mask_to_combination_id: bit i set when MODS[i] is present
    return sum(1 << i for i, m in enumerate(MODS) if m in p)


def f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def ci(d, nd, scale=1.0):
    return f"[{f(d['ci_low'] * scale, nd)}, {f(d['ci_high'] * scale, nd)}]"


def short(pid):
    return pid.removeprefix("BraTS-MET-").removesuffix("-000")


def combos():
    by = EV["baseline"]["student_by_condition"]
    rows = []
    for cond, r in by.items():
        p = present(cond)
        rows.append((-len(p), [MODS.index(m) for m in p], p, r, (r["NET"] + r["ED"] + r["ET"]) / 3))
    rows.sort(key=lambda t: (t[0], t[1]))
    out = ["| c | T1 | T1Gd | T2 | FLAIR | NET | ED | ET | Class mean | Time (s) |",
           "|---:|:-:|:-:|:-:|:-:|---:|---:|---:|---:|---:|"]
    for _, _, p, r, macro in rows:
        marks = " | ".join("●" if m in p else "○" for m in MODS)
        out.append(f"| {combination_id(p)} | {marks} | {f(r['NET'])} | {f(r['ED'])} | {f(r['ET'])} | "
                   f"**{f(macro)}** | {r['latency_s']:.1f} |")
    t = EV["baseline"]["teacher_complete"]
    tmacro = (t["NET"] + t["ED"] + t["ET"]) / 3
    out.append(f"| Teacher | ● | ● | ● | ● | {f(t['NET'], 4)} | {f(t['ED'])} | {f(t['ET'])} | "
               f"**{f(tmacro)}** | {t['latency_s']:.1f} |")
    mean_macro = sum(r[4] for r in rows) / len(rows)
    n_def = by["complete"]["NET_n_defined"]
    out += ["", f"Student, eight validation patients, each combination evaluated on all of them; teacher with "
                f"complete input only. NET is defined for {n_def} of the 8 patients and is 0.000 in every student "
                f"row; it is included in the class mean. Mean of the 15 student class means: **{f(mean_macro)}**. "
                f"c is the adapter index: T1 = 1, T1Gd = 2, T2 = 4, FLAIR = 8, summed over the sequences present."]
    return out


def v1_table():
    out = ["| Test arm (13 patients, 26 cases) | Class-mean Dice | WT FP (mL) | WT HD95 (mm) | Components / case "
           "| Matched lesions |", "|---|---:|---:|---:|---:|---:|"]
    for cfg, lab in (("A", "A: AdaMM output"), ("B", "B: foreground mask"), (SEL, "C*: B + size filter (selected)")):
        a, m = V1["by_config"][cfg]["all"], V1["by_config"][cfg]
        out.append(f"| {lab} | {f(a['class_mean_dice_mean'], 4)} | {f(a['WT_fp_volume_mm3_mean'] / 1000, 2)} | "
                   f"{f(a['WT_hd95_mm_mean'], 1)} | {f(a['WT_n_pred_lesions_mean'], 1)} | "
                   f"{m['matched_gt_lesions_total']} of {m['gt_lesions_total']} |")
    out += ["", "| Paired difference (case bootstrap, 1,000 resamples) | Class-mean Dice [95% CI] | WT FP mL [95% CI] "
                "| Matched lesions |", "|---|---|---|---|"]
    a_matched = V1["by_config"]["A"]["matched_gt_lesions_total"]
    for key, cfg, lab in ((f"{SEL}_vs_A", SEL, "C* − A (pre-registered)"), ("B_vs_A", "B", "B − A (exploratory)")):
        pc = V1["paired_comparisons"][key]
        out.append(f"| {lab} | {f(pc['class_mean_dice']['mean_diff'], 4, True)} {ci(pc['class_mean_dice'], 4)} | "
                   f"{f(pc['WT_fp_volume_mm3']['mean_diff'] / 1000, 2, True)} {ci(pc['WT_fp_volume_mm3'], 2, 1e-3)} | "
                   f"{a_matched} → {V1['by_config'][cfg]['matched_gt_lesions_total']} |")
    return out


def lost_table():
    out = ["| Case | Matched lesions, A → C* | Lost lesion: volume (mm³) and annotated classes "
           "| What had detected it (removed by C*) |", "|---|---|---|---|"]
    for c in LOST["cases"]:
        first = True
        for les in c["lesions_overlapped_by_A_but_not_by_selected"]:
            classes = ", ".join(f"{k} {v:g}" for k, v in les["gt_voxels_by_class"].items() if v)
            frags = "; ".join(f"{KIND.get(k['kind'], k['kind'])} fragment of {k['volume_mm3']:g} mm³ "
                              f"(below {k['threshold_mm3']:g})" for k in les["covering_components"])
            case = f"{short(c['patient'])}, {c['condition'].replace('missing_', 'missing ')}" if first else ""
            match = f"{c['matched_lesions_A']} → {c['matched_lesions_selected']}" if first else ""
            out.append(f"| {case} | {match} | {les['gt_volume_mm3']:g} ({classes}) | {frags} |")
            first = False
    lesions = [les for c in LOST["cases"] for les in c["lesions_overlapped_by_A_but_not_by_selected"]]
    drop = sum(c["matched_lesions_A"] - c["matched_lesions_selected"] for c in LOST["cases"])
    # The sentence below states these three facts; stop instead of printing it if the data say otherwise.
    check(all(k["kind"] == "edema_only" for les in lesions for k in les["covering_components"]),
          "every covering fragment is oedema-only")
    check(not any(les["overlap_outside_foreground_only"] for les in lesions), "no lost lesion was seen only outside F")
    check(V1["by_config"]["B"]["matched_gt_lesions_total"] == V1["by_config"]["A"]["matched_gt_lesions_total"],
          "B keeps every lesion A matched")
    check(drop == len(lesions) + 1, "one lost match comes from re-matching")
    out += ["", f"{len(lesions)} lesions in {len(LOST['cases'])} cases lost their only overlapping prediction; the "
                f"matched count fell by {drop} in these cases, the extra one through one-to-one re-matching. Every "
                f"covering fragment was oedema-only and inside the brain foreground, so foreground masking (B) kept "
                f"all of them."]
    return out


def v2_table():
    A, B = V2["by_config"]["A"], V2["by_config"]["B"]
    P, C = V2["primary_patient_cluster_bootstrap"], V2["secondary_case_level_bootstrap"]
    spec = [("Class-mean Dice", "class_mean_dice", 1, 4), ("WT Dice", "WT_dice", 1, 4),
            ("WT FP volume (mL)", "WT_fp_volume_mm3", 1e-3, 3), ("WT FN volume (mL)", "WT_fn_volume_mm3", 1e-3, 3),
            ("WT HD95 (mm)", "WT_hd95_mm", 1, 2), ("WT precision", "WT_precision", 1, 4),
            ("WT sensitivity", "WT_recall", 1, 4), ("Predicted components / case", "WT_n_pred_lesions", 1, 1)]
    out = ["| Metric (mean of 52 cases) | A | B | B − A | 95% CI (patient bootstrap) | Cases B > A / B < A |",
           "|---|---:|---:|---:|---|---|"]
    for lab, k, sc, nd in spec:
        p = P[k]
        cnt = f"{C[k]['n_higher']} / {C[k]['n_lower']}" if k in C and "n_higher" in C[k] else ""
        out.append(f"| {lab} | {f(A['all'][k + '_mean'] * sc, nd)} | {f(B['all'][k + '_mean'] * sc, nd)} | "
                   f"{f(p['mean_diff'] * sc, nd, True)} | {ci(p, nd, sc)} | {cnt} |")
    out.append(f"| Matched lesions (of {A['gt_lesions_total']}) | {A['matched_gt_lesions_total']} | "
               f"{B['matched_gt_lesions_total']} | 0 | no case lost a lesion | |")
    for cond, lab in (("complete", "complete input"), ("missing_T1Gd", "T1Gd missing")):
        pc = V2["primary_by_condition"][cond]["class_mean_dice"]
        out.append(f"| Class-mean Dice, {lab} | {f(A[cond]['class_mean_dice_mean'], 4)} | "
                   f"{f(B[cond]['class_mean_dice_mean'], 4)} | {f(pc['mean_diff'], 4, True)} | {ci(pc, 4)} | |")
    return out


def fill(text, name, lines):
    pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {name} missing in {GUIDE.name}")
    return pat.sub(lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text)


if __name__ == "__main__":
    text = GUIDE.read_text(encoding="utf-8")
    for name, fn in (("combos", combos), ("v1", v1_table), ("lost", lost_table), ("v2", v2_table)):
        text = fill(text, name, fn())
    GUIDE.write_text(text, encoding="utf-8")
    print("filled", GUIDE.relative_to(ROOT).as_posix())
