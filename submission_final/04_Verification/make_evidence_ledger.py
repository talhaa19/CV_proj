"""Write EVIDENCE_LEDGER.md: the quantitative claims of the report, the deck and the defense
documents, each with its value read from the artifacts and the exact file and key it comes from.

Values are read, never typed: a wrong key stops the script. Run from the repository root:

    .venv/Scripts/python.exe submission_final/04_Verification/make_evidence_ledger.py
"""
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = {
    "EV": "submission_final/04_Verification/evidence/evidence_values.json",
    "DV": "submission_final/04_Verification/evidence/derived_values.json",
    "V1": "artifacts/spatial_refinement/test_summary.json",
    "V2": "artifacts/spatial_refinement/confirmatory_v2/summary.json",
    "SEL": "configs/spatial_refinement_selected.json",
    "FC": "submission_final/01_Report/figures/figure_cases.json",
}
DATA = {k: json.loads((ROOT / p).read_text()) for k, p in SRC.items()}


def get(src, path):
    obj = DATA[src]
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        obj = obj[int(tok[1:-1])] if tok.startswith("[") else obj[tok]
    return obj


def utc(iso):
    return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%H:%M:%S UTC")


def mm(v, nd=1):
    return f"{v / 1000:.{nd}f} mL"


def ci(d, nd=4, scale=1.0):
    return f"{d['mean_diff'] * scale:+.{nd}f} [{d['ci_low'] * scale:.{nd}f}, {d['ci_high'] * scale:.{nd}f}]"


R, D, G, S = "report", "deck", "guide", "demo script"
# (claim, source, key, formatter, used in)
ROWS = {
    "Dataset and split": [
        ("Patients", "EV", "dataset.n_patients", str, (R, D, G)),
        ("Automated checks, failures", "EV", "dataset.checks", lambda v: f"{v[0]:,} checks, {v[1]} failed", (R, D, G)),
        ("Labels observed", "EV", "dataset.labels_observed", str, (R,)),
        ("Split train / validation / test", "EV", "dataset.split_counts", lambda v: " / ".join(map(str, v)), (R, D, G)),
        ("Split hash", "EV", "dataset.split_hash", lambda v: v[:8] + "...", (R,)),
        ("Protocol v1 test patients", "EV", "dataset.v1_test_patients", len, (R, D, G)),
        ("Protocol v2 test patients", "EV", "dataset.v2_test_patients", len, (R, D, G)),
    ],
    "Training": [
        ("Teacher epochs", "EV", "training.teacher.epochs", str, (R, D, G)),
        ("Teacher training loss, first to last epoch", "EV", "training.teacher.train_loss_first_last",
         lambda v: f"{v[0]:.3f} to {v[1]:.3f}", (R,)),
        ("Teacher validation loss, first to last epoch", "EV", "training.teacher.val_loss_first_last",
         lambda v: f"{v[0]:.3f} to {v[1]:.3f}", (R,)),
        ("Teacher seconds per epoch", "EV", "training.teacher.sec_per_epoch_min_max", lambda v: f"{v[0]:.0f} to {v[1]:.0f} s", (R,)),
        ("Teacher training time", "DV", "training_hours.teacher", lambda v: f"{v:.1f} h", (R, D, G)),
        ("Student epochs", "EV", "training.student.epochs", str, (R, D, G)),
        ("Student joint loss, first to last epoch", "EV", "training.student.train_loss_first_last",
         lambda v: f"{v[0]:.0f} to {v[1]:.0f}", (R,)),
        ("Student validation Dice, first epoch", "EV", "training.student.val_dice_first", lambda v: f"{v:.3f}", (R,)),
        ("Student best validation Dice (centre crops, no gate)", "EV", "training.student.best_val_dice",
         lambda v: f"{v:.3f}", (R, G)),
        ("Best epoch (1-based)", "EV", "training.student.best_epoch_index", lambda v: str(v + 1), (R, G)),
        ("Best epoch NET Dice on ungated validation crops", "EV", "training.student.best_epoch_per_class.NET",
         lambda v: f"{v:.3f}", (R, D, G)),
        ("Student seconds per epoch", "EV", "training.student.sec_per_epoch_min_max", lambda v: f"{v[0]:.0f} to {v[1]:,.0f} s", (R,)),
        ("Student training time / total", "DV", "training_hours", lambda v: f"{v['student']:.1f} h / {v['total']:.1f} h", (R, D, G)),
        ("Student training seed", "EV", "training.summary_corrected.seed", str, (R,)),
        ("Adapter draws per combination, of all updates", "EV", "training.adapter_usage",
         lambda v: f"{v['min']} to {v['max']} of {v['total']:,}", (R, D, G)),
        ("Share of updates per combination", "DV", "adapter_share_of_updates", lambda v: f"{100 * v:.1f}% (about 7%)", (R, G)),
    ],
    "Model size (parameter count of the frozen architecture)": [
        ("Student parameters", "DV", "parameters.student_total_M", lambda v: f"{v:.1f} M", (R, D, G)),
        ("Adapter bank / one adapter", "DV", "parameters", lambda v: f"{v['adapter_bank_M']:.1f} M / {v['per_adapter_M']:.2f} M", (R, G)),
        ("Parameters active per forward pass", "DV", "parameters.active_per_forward_M", lambda v: f"{v:.2f} M", (R, G)),
        ("Teacher parameters", "DV", "parameters.teacher_M", lambda v: f"{v:.2f} M", (R, G)),
    ],
    "Compute": [
        ("Training step at the paper's input size (probe)", "DV", "paper_size_probe",
         lambda v: f"{v['step_s']:.1f} s, {v['rss_after_forward_gb']:.1f} GB", (R, D, G)),
        ("Epoch at that size / 1,000 epochs", "DV", "paper_size_probe",
         lambda v: f"{v['epoch_hours_137']:.1f} h / {v['days_for_1000_epochs']:.0f} days", (R, D, G)),
        ("Training step on real data, 64^3 / 96^3 / 128^3", "EV", "compute.patch_benchmark",
         lambda v: " / ".join(f"{r['mean_step_seconds']:.1f} s" for r in sorted(v, key=lambda r: r["patch_size"])), (R, D, G)),
        ("Student inference per volume, 15 combinations", "EV", "baseline.student_latency_condition_means_min_max",
         lambda v: f"{v[0]:.1f} to {v[1]:.1f} s", (R, G)),
        ("Teacher inference per volume", "EV", "baseline.teacher_complete.latency_s", lambda v: f"{v:.1f} s", (R, G)),
        ("Student inference during the v2 run", "EV", "compute.v2_inference_latency_s_mean", lambda v: f"{v:.1f} s", (R,)),
        ("Refinement B (v2) / B and C (v1)", "EV", "compute",
         lambda v: f"{v['v2_refinement_latency_s_mean']:.1f} s / {v['v1_refinement_latency_s_mean']:.1f} s", (R, D, G)),
        ("Web jobs of the screenshot tour, complete / T1Gd missing", "DV", "app_tour",
         lambda v: f"{v['complete_latency_s']:.1f} s / {v['missing_T1Gd_latency_s']:.1f} s", (R, G, S)),
    ],
    "Baseline, eight validation patients": [
        ("Student, complete input: NET / ED / ET / class mean", "EV", "baseline",
         lambda v: " / ".join(f"{v['student_by_condition']['complete'][c]:.3f}" for c in ("NET", "ED", "ET"))
         + f" / {v['student_complete_macro']:.3f}", (R, D, G)),
        ("Teacher, complete input: NET / ED / ET / class mean", "EV", "baseline",
         lambda v: " / ".join(f"{v['teacher_complete'][c]:.4f}" for c in ("NET", "ED", "ET"))
         + f" / {v['teacher_complete_macro']:.3f}", (R, D, G)),
        ("Student class mean averaged over 15 combinations", "DV", "combinations.mean_of_class_means",
         lambda v: f"{v:.3f}", (R, D, G)),
        ("ED Dice: lowest with FLAIR / highest without", "DV", "combinations",
         lambda v: f"{v['ED_min_with_FLAIR']:.4f} / {v['ED_max_without_FLAIR']:.4f}", (R, D, G)),
        ("ET Dice: highest without T1Gd (combinations without T1Gd)", "DV", "combinations",
         lambda v: f"{v['ET_max_without_T1Gd']:.1e} ({v['n_without_T1Gd']} combinations)", (R, D, G)),
        ("ED Dice with T1 alone", "EV", "baseline.student_by_condition.missing_T1Gd_T2_FLAIR.ED", lambda v: f"{v:.3f}", (R, G)),
        ("Patients with NET in the ground truth, and their NET volumes", "EV", "baseline.patients_with_net_gt_complete",
         lambda v: f"{len(v)} of 8: " + ", ".join(f"{x[1]:,.0f}" for x in sorted(v, key=lambda x: x[1])) + " mm3", (R, D, G)),
        ("Student NET false-positive volume, all 120 observations", "EV", "baseline.student_net_fp_volume_total_mm3",
         str, (R,)),
        ("Checkpoint choice on 6 validation patients, best / last", "EV", "selection",
         lambda v: f"{v['best_macro']:.3f} / {v['last_macro']:.3f} ({v['n_patients']} patients)", (R, G)),
        ("Deployed student checkpoint SHA-256", "EV", "baseline.checkpoint_sha256", lambda v: v[:12] + "...", (R,)),
    ],
    "Presence gate (cached outputs, 47 patients x 2 conditions)": [
        ("Cases", "DV", "gate_presence.n_cases", str, (R, D, G)),
        ("NET presence probability, range; cases above 0.5", "DV", "gate_presence.NET",
         lambda v: f"{v['min']:.3f} to {v['max']:.3f}; {v['n_open']}", (R, D, G)),
        ("ED presence probability, range; cases above 0.5", "DV", "gate_presence.ED",
         lambda v: f"{v['min']:.3f} to {v['max']:.3f}; {v['n_open']}", (R, D, G)),
        ("ET presence probability, range; cases above 0.5", "DV", "gate_presence.ET",
         lambda v: f"{v['min']:.3f} to {v['max']:.3f}; {v['n_open']}", (R, D, G)),
    ],
    "False positives (protocol v2 baseline A, 52 cases)": [
        ("Predicted components per case", "V2", "by_config.A.all.WT_n_pred_lesions_mean", lambda v: f"{v:.1f}", (R, D, G)),
        ("Annotated lesions per case", "DV", "v2.gt_lesions_per_case", lambda v: f"{v:.1f}", (R, D, G)),
        ("Components matching no lesion, per case", "DV", "v2.lesion_fp_components_per_case_A", lambda v: f"{v:.1f}", (R, G)),
        ("False-positive / false-negative volume per case", "V2", "by_config.A.all",
         lambda v: f"{mm(v['WT_fp_volume_mm3_mean'])} / {mm(v['WT_fn_volume_mm3_mean'])}", (R, D, G)),
        ("Voxel precision / sensitivity", "V2", "by_config.A.all",
         lambda v: f"{v['WT_precision_mean']:.3f} / {v['WT_recall_mean']:.3f}", (R, D, G)),
        ("Figure 6, largest false-positive case: patient, FP, WT Dice", "FC", "fig6[0]",
         lambda v: f"{v['patient'][10:15]}, {v['WT_fp_mL']:.1f} mL, {v['WT_dice']:.3f}", (R, G)),
        ("Figure 6, largest NET case: patient, NET volume, NET predicted", "FC", "fig6[1]",
         lambda v: f"{v['patient'][10:15]}, {v['NET_gt_mm3']:,.0f} mm3, {v['NET_pred_vox']} voxels", (R, D, G)),
    ],
    "Protocol v1": [
        ("Selected configuration and its frozen time", "SEL", "",
         lambda v: f"{v['selected']['config']['name']}, frozen {utc(v['frozen_at'])} on 6 December 2026", (R, D, G)),
        ("Validation class-mean Dice: A / C* / C with t_ed 1000", "EV", "v1.validation.configs",
         lambda v: f"{v['A']['class_mean_dice']:.4f} / {v['C_core50_edema250']['class_mean_dice']:.4f} / "
                   f"{v['C_core0_edema1000']['class_mean_dice']:.4f}", (R,)),
        ("Test, C* - A class-mean Dice [95% CI]", "EV", "v1.test.C_vs_A.class_mean_dice", ci, (R, D, G)),
        ("Test, C* - A false-positive volume / HD95", "EV", "v1.test.C_vs_A",
         lambda v: f"{v['WT_fp_volume_mm3']['mean_diff'] / 1000:+.2f} mL / {v['WT_hd95_mm']['mean_diff']:+.1f} mm", (R, D, G)),
        ("Test, predicted components per case, A to C*", "V1", "by_config",
         lambda v: f"{v['A']['all']['WT_n_pred_lesions_mean']:.0f} to {v['C_core50_edema250']['all']['WT_n_pred_lesions_mean']:.0f}",
         (R, G)),
        ("Test, matched lesions A / C* / B, of all", "EV", "v1.test.configs",
         lambda v: f"{v['A']['matched_lesions']} / {v['C_core50_edema250']['matched_lesions']} / "
                   f"{v['B']['matched_lesions']} of {v['A']['gt_lesions']}", (R, D, G)),
        ("Test, B - A class-mean Dice [95% CI]; cases higher / lower", "EV", "v1.test.B_vs_A.class_mean_dice",
         lambda v: f"{ci(v)}; {v['n_higher']} / {v['n_lower']}", (R, D, G)),
        ("Test, B - A false-positive volume [95% CI]", "EV", "v1.test.B_vs_A.WT_fp_volume_mm3",
         lambda v: ci(v, 2, 1e-3) + " mL", (R, G)),
        ("Pre-registered verdict and its time", "EV", "v1.frozen_selection_file.test_verdict",
         lambda v: f"{v['verdict']}, {utc(v['evaluated_at'])}", (R, D, G)),
        ("Lost-lesion audit: lesions, cases, matched-count drop", "DV", "v1_lost",
         lambda v: f"{v['lesions_listed']} lesions, {v['cases']} cases, drop {v['matched_drop']}", (R, D, G)),
        ("Lost lesions: volume range; covering fragment range; all oedema-only", "DV", "v1_lost",
         lambda v: f"{v['gt_volume_min']:.0f} to {v['gt_volume_max']:,.0f} mm3; {v['component_min']:.0f} to "
                   f"{v['component_max']:.0f} mm3; {v['all_edema_only']}", (R, D, G)),
        ("Figure 7: patient, slice, TP voxels removed, lesions, WT Dice", "FC", "fig7",
         lambda v: f"{v['patient'][10:15]}, {v['axial']}, {v['removed_tp_vox_total']} ({v['removed_tp_vox_slice']} on the "
                   f"slice), {v['A_lesion_tp']} to {v['C_lesion_tp']}, {v['A_WT_dice']:.3f} to {v['C_WT_dice']:.3f}", (R, D, G)),
    ],
    "Protocol v2": [
        ("Pre-registration commit and time", "V2", "preregistration",
         lambda v: f"{v['protocol_commit'][:7]}, {utc(v['protocol_committed_at'])}", (R, D, G)),
        ("Run started / finished", "V2", "", lambda v: f"{utc(v['run_started_at'])} / {utc(v['run_finished_at'])}", (R, D, G)),
        ("Patients, cases", "V2", "", lambda v: f"{len(v['patients'])}, {v['n_cases']}", (R, D, G)),
        ("Bootstrap resamples and seed", "EV", "v2.primary.class_mean_dice", lambda v: f"{v['n_boot']:,}, seed {v['seed']}", (R, D, G)),
        ("B - A class-mean Dice [95% CI, patient bootstrap]", "V2", "primary_patient_cluster_bootstrap.class_mean_dice",
         ci, (R, D, G)),
        ("B - A false-positive volume [95% CI]", "V2", "primary_patient_cluster_bootstrap.WT_fp_volume_mm3",
         lambda v: ci(v, 3, 1e-3) + " mL", (R, D, G)),
        ("Cases with higher / lower class-mean Dice", "V2", "secondary_case_level_bootstrap.class_mean_dice",
         lambda v: f"{v['n_higher']} / {v['n_lower']}", (R, D, G)),
        ("Cases with lower false-positive volume", "V2", "secondary_case_level_bootstrap.WT_fp_volume_mm3",
         lambda v: str(v["n_lower"]), (R, G)),
        ("False-negative volume change (all cases)", "V2", "primary_patient_cluster_bootstrap.WT_fn_volume_mm3",
         lambda v: f"{v['mean_diff']:.1f} mm3 [{v['ci_low']:.1f}, {v['ci_high']:.1f}]", (R, G)),
        ("Cases where HD95 rose / fell", "V2", "secondary_case_level_bootstrap.WT_hd95_mm",
         lambda v: f"{v['n_higher']} / {v['n_lower']}", (G,)),
        ("Matched lesions A / B, of all", "V2", "by_config",
         lambda v: f"{v['A']['matched_gt_lesions_total']} / {v['B']['matched_gt_lesions_total']} of {v['A']['gt_lesions_total']}",
         (R, D, G)),
        ("Class-mean Dice of A", "V2", "by_config.A.all.class_mean_dice_mean", lambda v: f"{v:.4f}", (R, D, G)),
        ("Gain by condition: complete / T1Gd missing", "V2", "primary_by_condition",
         lambda v: f"{v['complete']['class_mean_dice']['mean_diff']:+.4f} / {v['missing_T1Gd']['class_mean_dice']['mean_diff']:+.4f}",
         (R, G)),
        ("Gain in percentage points / relative to A", "DV", "v2",
         lambda v: f"{v['dice_diff_percentage_points']:.2f} / {v['dice_diff_relative_pct']:.1f}%", (R, D, G)),
        ("False-positive volume removed / remaining inside the foreground", "DV", "v2",
         lambda v: f"{v['fp_share_removed_pct']:.1f}% / {v['fp_share_inside_foreground_pct']:.1f}%", (R, D, G)),
        ("Lesions detected, pooled / mean per case", "DV", "v2",
         lambda v: f"{v['pooled_lesion_detection_pct']:.0f}% / {v['lesion_recall_per_case_mean_A']:.2f}", (R, G)),
        ("Pre-registered verdict", "V2", "verdict", str, (R, D, G)),
        ("Figure 8: patient, slices, voxels removed, false-positive volume", "FC", "fig8",
         lambda v: f"{v['patient'][10:15]}, axial {v['axial']} and 34, {v['removed_vox_total']:,} ({v['removed_tp_vox']} true "
                   f"positive), {v['A_fp_mL']:.2f} to {v['B_fp_mL']:.2f} mL", (R, D, G)),
    ],
    "Application and demo": [
        ("Demo patient 00090, complete input: ED Dice, ED false positive / missed", "EV", "baseline.demo_sample_00090_complete",
         lambda v: f"{float(v['ED_dice']):.1f}, {float(v['ED_fp_volume_mm3']):,.0f} / {float(v['ED_fn_volume_mm3']):.0f} mm3",
         (R, D, G, S)),
        ("HTTP check, ED voxels: complete (00090) / T1Gd missing (00100)", "EV", "compute.http_verification",
         lambda v: f"{v['complete']['voxel_counts']['ED']:,} / {v['missing_T1Gd']['voxel_counts']['ED']:,}", (R, S)),
        ("Screenshot tour, ED voxels: complete / T1Gd missing (both 00090)", "DV", "app_tour",
         lambda v: f"{v['complete_ED_voxels']:,} / {v['missing_T1Gd_ED_voxels']:,}", (R,)),
        ("Test suite before d2bd26d: passed / skipped", "DV", "tests", lambda v: f"{v['passed']} / {v['skipped']}", (R, G)),
    ],
}

NOT_ARTIFACTS = [
    ("Hardware: Intel Core i5-3470 at 3.20 GHz, 4 cores, 15.9 GiB RAM, no CUDA GPU (Intel HD Graphics only)",
     "Read on 6 December 2026 with `Get-CimInstance Win32_Processor`, `Win32_ComputerSystem`, `Win32_VideoController`"),
    ("Software: Python 3.12.10, PyTorch 2.15.0+cpu, MONAI 1.6.2",
     "Read on 6 December 2026 from the project environment (`torch.__version__`, `monai.__version__`)"),
    ("Paper values: 7.10 M parameters, 82 ms per volume (GPU), 1,000 epochs, 160 x 192 x 168 input, Table 9 Dice "
     "(WT 70.87, mean 63.43; ET 68.48, mean 53.50)",
     "Zhu et al., AdaMM, Medical Image Analysis 2026 (doi 10.1016/j.media.2026.104108); shown for orientation only"),
    ("Deployed Vercel bundle sends no X-API-Key header and calls a trycloudflare.com address",
     "Read on 6 December 2026 from the bundle served at https://cv-proj-flame.vercel.app/ (static files only; "
     "the backend was not contacted)"),
    ("Cached research output, patient 00100 without T1Gd: 32,381 ED voxels, no NET or ET",
     "`data/processed/spatial_refinement_cache/BraTS-MET-00100-000__missing_T1Gd.nii.gz` (local cache, not committed); "
     "the same count is in the committed HTTP check above"),
]


def commit_rows():
    out = []
    for h, row in DATA["EV"]["commits"].items():
        r = subprocess.run(["git", "-C", str(ROOT), "show", "-s", "--format=%cI", row["sha"]], capture_output=True, text=True)
        ok = r.returncode == 0 and r.stdout.strip() == row["committed"]
        out.append(f"| `{h}` | {row['committed']} ({utc(row['committed'])}) | {row['subject']} | {'yes' if ok else '**NO**'} |")
    return out


def main():
    lines = ["# Evidence ledger", "",
             "Every quantitative claim of the report (`01_Report/main.tex`), the deck and the defense documents, with "
             "its value read from the committed artifacts and the exact file and key. Generated by "
             "`04_Verification/make_evidence_ledger.py`; a key that does not exist stops the script, so every row "
             "below was read, not typed. The three number audits (`report_number_audit.md`, `deck_number_audit.md`, "
             "`docs_number_audit.md`) check the other direction: that no number in the documents lacks a source.", "",
             "## Where the evidence files come from", "",
             "| File | Built by | From |", "|---|---|---|",
             "| `evidence_values.json` | `evidence/extract_evidence.py` | `artifacts/adamm_cpu/` (dataset validation, training "
             "histories and summaries, adapter usage, per-patient validation results, selection, feasibility probe, "
             "benchmark, HTTP check), `data/manifests/` split, `artifacts/spatial_refinement/` (v1, v2, lost lesions), "
             "`configs/spatial_refinement_selected.json`, git |",
             "| `derived_values.json` | `evidence/derive_values.py` | evidence_values.json, the frozen model code (parameter "
             "counts), cached inference metadata (gate probabilities), v1 and v2 summaries, the screenshot capture log, "
             "the test-suite log |",
             "| `figure_cases.json` | `01_Report/figures/src/make_figures.py` | figure cases chosen by fixed rules from the "
             "v1 and v2 per-case results |", ""]
    for section, rows in ROWS.items():
        lines += [f"## {section}", "", "| Claim | Value | Source file | Key | Used in |", "|---|---|---|---|---|"]
        for claim, src, key, fmt, used in rows:
            value = fmt(get(src, key) if key else DATA[src])
            lines.append(f"| {claim} | {value} | `{SRC[src]}` | `{key or '(top level)'}` | {', '.join(used)} |")
        lines.append("")
    lines += ["## Commits recorded in the evidence file", "",
              "Commit `00cff8b` (anonymous frontend), named only in the defense guide, is checked against git in "
              "`docs_number_audit.md`.", "",
              "| Commit | Committed | Subject | Matches git |", "|---|---|---|---|", *commit_rows(), "",
              "## Facts that are not experiment artifacts", "", "| Fact | Source |", "|---|---|",
              *[f"| {a} | {b} |" for a, b in NOT_ARTIFACTS], ""]
    (HERE / "EVIDENCE_LEDGER.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote EVIDENCE_LEDGER.md,", sum(len(r) for r in ROWS.values()), "claims")


if __name__ == "__main__":
    main()
