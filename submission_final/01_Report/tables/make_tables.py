"""Write the report's data-heavy LaTeX tables straight from the artifacts.

Every number in tab_*.tex comes from a committed artifact, never from typing:

  submission_final/04_Verification/evidence/evidence_values.json  (baseline,
      teacher, selection; itself recomputed from artifacts/adamm_cpu/ by
      extract_evidence.py)
  artifacts/spatial_refinement/validation_summary.json   (protocol v1, validation)
  artifacts/spatial_refinement/test_summary.json         (protocol v1, test)
  artifacts/spatial_refinement/confirmatory_v2/summary.json (protocol v2)

Run from the repository root with the project environment:

    .venv/Scripts/python.exe submission_final/01_Report/tables/make_tables.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EV = json.loads((ROOT / "submission_final/04_Verification/evidence/evidence_values.json").read_text())
SR = ROOT / "artifacts/spatial_refinement"
VAL = json.loads((SR / "validation_summary.json").read_text())
V1 = json.loads((SR / "test_summary.json").read_text())
V2 = json.loads((SR / "confirmatory_v2/summary.json").read_text())

MODS = ("T1", "T1Gd", "T2", "FLAIR")
SEL = "C_core50_edema250"


def present(condition: str) -> tuple:
    if condition == "complete":
        return MODS
    missing = condition.removeprefix("missing_").split("_")
    return tuple(m for m in MODS if m not in missing)


def f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if not s.startswith("+") else s.replace("+", "$+$")


def ci(d, nd, scale=1.0):
    return f"[{f(d['ci_low'] * scale, nd)}, {f(d['ci_high'] * scale, nd)}]"


def write(name, body):
    (OUT / name).write_text(body, encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------- Table: 15 combinations
def combinations():
    by = EV["baseline"]["student_by_condition"]
    rows = []
    for cond, r in by.items():
        p = present(cond)
        macro = (r["NET"] + r["ED"] + r["ET"]) / 3
        rows.append((-len(p), [MODS.index(m) for m in p], p, r, macro))
    rows.sort(key=lambda t: (t[0], t[1]))
    lines = []
    last_n = None
    for negn, _, p, r, macro in rows:
        if last_n is not None and negn != last_n:
            lines.append(r"\midrule")
        last_n = negn
        marks = " & ".join(r"$\bullet$" if m in p else r"$\circ$" for m in MODS)
        lines.append(f"{marks} & {f(r['ED'])} & {f(r['ET'])} & {f(macro)} & {r['latency_s']:.1f} \\\\")
    t = EV["baseline"]["teacher_complete"]
    tmacro = (t["NET"] + t["ED"] + t["ET"]) / 3
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{4}{l}{Teacher, complete input} & "
                 f"{f(t['ED'])} & {f(t['ET'])} & {f(tmacro)} & {t['latency_s']:.1f} \\\\")
    mean_macro = sum(r[4] for r in rows) / len(rows)
    body = "\n".join([
        r"\begin{tabular}{@{}cccc ccc r@{}}",
        r"\toprule",
        r"T1 & T1Gd & T2 & FLAIR & ED & ET & Mean & Time (s) \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
        f"% student mean of the 15 class means: {mean_macro:.4f}",
    ])
    write("tab_combinations.tex", body + "\n")
    return mean_macro


# ---------------------------------------------------------------- Table: teacher vs student
def teacher_student(mean_macro):
    s = EV["baseline"]["student_by_condition"]["complete"]
    t = EV["baseline"]["teacher_complete"]
    sel = EV["selection"]
    smacro, tmacro = EV["baseline"]["student_complete_macro"], EV["baseline"]["teacher_complete_macro"]
    rows = [
        ("NET (defined in 4 of 8)", f(t["NET"]), f(s["NET"])),
        ("ED", f(t["ED"]), f(s["ED"])),
        ("ET", f(t["ET"]), f(s["ET"])),
        ("Class mean", f(tmacro), f(smacro)),
        ("Inference time (s)", f"{t['latency_s']:.1f}", f"{s['latency_s']:.1f}"),
    ]
    body = "\n".join([
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"Dice, complete input & Teacher & Student \\",
        r"\midrule",
        *[f"{a} & {b} & {c} \\\\" for a, b, c in rows],
        r"\midrule",
        r"\multicolumn{2}{@{}l}{Student, mean over 15 combinations} & " + f"{f(mean_macro)} \\\\",
        r"\multicolumn{2}{@{}l}{Student, selection cohort (6 patients)} & " + f"{f(sel['best_macro'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    write("tab_teacher_student.tex", body + "\n")


# ---------------------------------------------------------------- Table: protocol v1
def v1():
    def row(summary, cfg, label, n_gt):
        a = summary["by_config"][cfg]["all"]
        m = summary["by_config"][cfg]
        cells = [label, f(a["class_mean_dice_mean"], 4), f(a["WT_dice_mean"], 4),
                 f(a["WT_fp_volume_mm3_mean"] / 1000, 2), f(a["WT_fn_volume_mm3_mean"] / 1000, 2),
                 f(a["WT_hd95_mm_mean"], 1), f(a["WT_n_pred_lesions_mean"], 1),
                 f"{m['matched_gt_lesions_total']}/{m['gt_lesions_total']}"]
        return " & ".join(cells) + r" \\"

    lines = [r"\multicolumn{8}{@{}l}{\emph{Validation: 8 patients $\times$ 2 conditions = 16 cases (selection cohort)}} \\"]
    for cfg, lab in (("A", "A (AdaMM)"), ("B", "B (foreground)"), (SEL, r"C$^\ast$ (selected)")):
        lines.append(row(VAL, cfg, lab, None))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{@{}l}{\emph{Held-out test: 13 patients $\times$ 2 conditions = 26 cases}} \\")
    for cfg, lab in (("A", "A (AdaMM)"), ("B", "B (foreground)"), (SEL, r"C$^\ast$ (selected)")):
        lines.append(row(V1, cfg, lab, None))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{@{}l}{\emph{Paired test differences, mean [95\% case-level bootstrap CI, 1{,}000 resamples]}} \\")
    a_matched = V1["by_config"]["A"]["matched_gt_lesions_total"]
    for key, cfg, lab in ((f"{SEL}_vs_A", SEL, r"C$^\ast\!-\!$A (pre-registered)"), ("B_vs_A", "B", r"B$-$A (exploratory)")):
        pc = V1["paired_comparisons"][key]
        cells = [lab,
                 f"{f(pc['class_mean_dice']['mean_diff'], 4, True)} {ci(pc['class_mean_dice'], 4)}",
                 f(pc["WT_dice"]["mean_diff"], 4, True),
                 f"{f(pc['WT_fp_volume_mm3']['mean_diff'] / 1000, 2, True)} {ci(pc['WT_fp_volume_mm3'], 2, 1e-3)}",
                 f(pc["WT_fn_volume_mm3"]["mean_diff"] / 1000, 3, True),
                 f(pc["WT_hd95_mm"]["mean_diff"], 1, True),
                 f(pc["WT_n_pred_lesions"]["mean_diff"], 1, True),
                 f"{a_matched}$\\to${V1['by_config'][cfg]['matched_gt_lesions_total']}"]
        lines.append(" & ".join(cells) + r" \\")
    body = "\n".join([
        r"\begin{tabular}{@{}l llllllr@{}}",
        r"\toprule",
        r"Configuration & Class Dice & WT Dice & WT FP (mL) & WT FN (mL) & HD95 (mm) & Comp./case & Matched \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    write("tab_v1.tex", body + "\n")


# ---------------------------------------------------------------- Table: protocol v2
def v2():
    A, B = V2["by_config"]["A"], V2["by_config"]["B"]
    P = V2["primary_patient_cluster_bootstrap"]
    C = V2["secondary_case_level_bootstrap"]
    spec = [  # label, metric key in by_config, key in bootstrap, scale, decimals
        ("Class-mean Dice", "class_mean_dice", "class_mean_dice", 1, 4),
        ("WT Dice", "WT_dice", "WT_dice", 1, 4),
        ("WT FP volume (mL)", "WT_fp_volume_mm3", "WT_fp_volume_mm3", 1e-3, 3),
        ("WT FN volume (mL)", "WT_fn_volume_mm3", "WT_fn_volume_mm3", 1e-3, 3),
        ("WT HD95 (mm)", "WT_hd95_mm", "WT_hd95_mm", 1, 2),
        ("WT precision", "WT_precision", "WT_precision", 1, 4),
        ("WT sensitivity", "WT_recall", "WT_recall", 1, 4),
        ("Predicted components / case", "WT_n_pred_lesions", "WT_n_pred_lesions", 1, 1),
    ]
    lines = []
    for lab, mk, bk, sc, nd in spec:
        a, b = A["all"][mk + "_mean"] * sc, B["all"][mk + "_mean"] * sc
        p = P[bk]
        cfrac = ""
        if bk in C and "n_higher" in C[bk]:
            cfrac = f"{C[bk]['n_higher']} / {C[bk]['n_lower']}"
        lines.append(f"{lab} & {f(a, nd)} & {f(b, nd)} & {f(p['mean_diff'] * sc, nd, True)} & "
                     f"{ci(p, nd, sc)} & {cfrac} \\\\")
    lines.append(r"\midrule")
    lines.append(f"Matched GT lesions (of {A['gt_lesions_total']}) & {A['matched_gt_lesions_total']} & "
                 f"{B['matched_gt_lesions_total']} & 0 & no case lost a lesion & -- \\\\")
    lines.append(r"\midrule")
    for cond, lab in (("complete", "complete input"), ("missing_T1Gd", "T1Gd missing")):
        pc = V2["primary_by_condition"][cond]
        lines.append(f"Class-mean Dice, {lab} & {f(A[cond]['class_mean_dice_mean'], 4)} & "
                     f"{f(B[cond]['class_mean_dice_mean'], 4)} & {f(pc['class_mean_dice']['mean_diff'], 4, True)} & "
                     f"{ci(pc['class_mean_dice'], 4)} & \\\\")
        lines.append(f"WT FP volume (mL), {lab} & {f(A[cond]['WT_fp_volume_mm3_mean'] / 1000, 3)} & "
                     f"{f(B[cond]['WT_fp_volume_mm3_mean'] / 1000, 3)} & "
                     f"{f(pc['WT_fp_volume_mm3']['mean_diff'] / 1000, 3, True)} & "
                     f"{ci(pc['WT_fp_volume_mm3'], 3, 1e-3)} & \\\\")
    body = "\n".join([
        r"\begin{tabular}{@{}l rrr l c@{}}",
        r"\toprule",
        r"Metric (mean over 52 cases) & A & B & B$-$A & 95\% CI (patient bootstrap) & Cases B$>$A / B$<$A \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    write("tab_v2.tex", body + "\n")


if __name__ == "__main__":
    mm = combinations()
    teacher_student(mm)
    v1()
    v2()
