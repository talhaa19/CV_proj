# Defense documents number audit

Every number in `submission_final/03_Defense/DEFENSE_GUIDE.md`, `submission_final/03_Defense/DEMO_SCRIPT.md`, looked up in the artifacts with the same rules as the report and deck audits. Skipped: code blocks, code spans (file paths, line numbers, identifiers), display equations, link targets and the m:ss marks of the demo timeline. The guide's Appendix B to E tables are written by `03_Defense/make_guide_tables.py` from the artifacts and are checked here as well.

Numbers checked: 280; unmatched: 0. Times of day checked: 5; unverified: 0. Commit hashes checked: 4; unknown: 0.

## Times of day

| Document | Time (UTC) | Source |
|---|---|---|
| DEFENSE_GUIDE.md | 09:49:31 | `evidence.v2.preregistration.protocol_committed_at` = 2026-12-06T14:49:31+05:00 |
| DEFENSE_GUIDE.md | 09:49:55 | `evidence.v2.run[0]` = 2026-12-06T09:49:55.975432+00:00 |
| DEFENSE_GUIDE.md | 09:49:31 | `evidence.v2.preregistration.protocol_committed_at` = 2026-12-06T14:49:31+05:00 |
| DEFENSE_GUIDE.md | 09:49:55 | `evidence.v2.run[0]` = 2026-12-06T09:49:55.975432+00:00 |
| DEFENSE_GUIDE.md | 08:19:58 | `evidence.v1.frozen_selection_file.frozen_at` = 2026-12-06T08:19:58.332221+00:00 |

## Commits named

| Hash | Committed | Subject |
|---|---|---|
| 00cff8b | 2026-12-06T14:09:37+05:00 | fix(frontend): remove demo authentication and use anonymous API transport |
| 698efbe | 2026-12-06T14:49:31+05:00 | feat(research): pre-register protocol v2, foreground masking on 26 untouched patients |
| bef000a | 2026-12-06T14:24:29+05:00 | feat(research): spatial refinement results, verdict not supported |
| d2bd26d | 2026-12-06T16:27:56+05:00 | fix(api): delete a study's cached meshes; check mesh requests first |

## Numbers

| Number | Documents | Artifact hits | First match / reason |
|---|---|---|---|
| 0 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 19360 | `evidence:dataset.n_patients (mm3->mL)` |
| 0.000 | DEFENSE_GUIDE.md | 11618 | `evidence:dataset.checks[1]` |
| 0.0000 | DEFENSE_GUIDE.md | 10056 | `evidence:dataset.checks[1]` |
| 0.0001 | DEFENSE_GUIDE.md | 375 | `evidence:training.student.val_dice_first (mm3->mL)` |
| 0.0002 | DEFENSE_GUIDE.md | 414 | `evidence:training.student.best_val_dice (mm3->mL)` |
| 0.0003 | DEFENSE_GUIDE.md | 588 | `evidence:training.student.best_epoch_per_class.ED (mm3->mL)` |
| 0.0004 | DEFENSE_GUIDE.md | 100 | `evidence:baseline.teacher_complete.ED (mm3->mL)` |
| 0.0006 | DEFENSE_GUIDE.md | 80 | `evidence:v1.validation.configs.A.WT_lesion_recall (mm3->mL)` |
| 0.0007 | DEFENSE_GUIDE.md | 53 | `evidence:v2.primary.class_mean_dice.mean_diff` |
| 0.0008 | DEFENSE_GUIDE.md | 26 | `evidence:v1.test.B_vs_A.class_mean_dice.mean_diff` |
| 0.0010 | DEFENSE_GUIDE.md | 140 | `evidence:dataset.labels_observed[1] (mm3->mL)` |
| 0.0012 | DEFENSE_GUIDE.md | 14 | `evidence:training.teacher.train_loss_first_last[1] (mm3->mL)` |
| 0.0013 | DEFENSE_GUIDE.md | 21 | `evidence:v1.test.B_vs_A.WT_precision.ci_low` |
| 0.0014 | DEFENSE_GUIDE.md | 48 | `evidence:v1.test.B_vs_A.class_mean_dice.ci_high` |
| 0.0017 | DEFENSE_GUIDE.md | 43 | `evidence:v2.by_condition.complete.class_mean_dice.ci_high` |
| 0.0020 | DEFENSE_GUIDE.md | 74 | `evidence:dataset.labels_observed[2] (mm3->mL)` |
| 0.0021 | DEFENSE_GUIDE.md | 13 | `evidence:v1.test.B_vs_A.ED_dice.mean_diff` |
| 0.0025 | DEFENSE_GUIDE.md | 13 | `evidence:v2.primary.WT_dice.mean_diff` |
| 0.0031 | DEFENSE_GUIDE.md | 5 | `evidence:v1.test.C_vs_A.class_mean_dice.ci_high` |
| 0.0033 | DEFENSE_GUIDE.md | 7 | `evidence:v2.primary.WT_precision.mean_diff` |
| 0.0040 | DEFENSE_GUIDE.md | 168 | `evidence:baseline.student_by_condition.complete.n_present (mm3->mL)` |
| 0.0049 | DEFENSE_GUIDE.md | 6 | `evidence:v2.primary.WT_precision.ci_high` |
| 0.0076 | DEFENSE_GUIDE.md | 9 | `evidence:baseline.teacher_complete.NET` |
| 0.010 | DEFENSE_GUIDE.md | 39 | `evidence:v1.test.C_vs_A.WT_precision.mean_diff` |
| 0.030 | DEFENSE_GUIDE.md | 25 | `evidence:baseline.student_by_condition.complete.latency_s (mm3->mL)` |
| 0.054 | DEFENSE_GUIDE.md | 12 | `v1_validation:by_config.C_core0_edema50.all.WT_lesion_fp_mean (mm3->mL)` |
| 0.061 | DEFENSE_GUIDE.md | 5 | `evidence:baseline.demo_sample_00090_complete.ET_fn_volume_mm3 (mm3->mL)` |
| 0.062 | DEFENSE_GUIDE.md | 2 | `v1_test:by_config.B.all.ET_hd95_mm_mean (mm3->mL)` |
| 0.07 | DEFENSE_GUIDE.md | 105 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED` |
| 0.070 | DEFENSE_GUIDE.md | 5 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED` |
| 0.074 | DEFENSE_GUIDE.md | 3 | `evidence:compute.feasibility_probe.results[0].forward_teacher_s` |
| 0.087 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.B_vs_A.ED_dice.ci_low (x100 %)` |
| 0.088 | DEFENSE_GUIDE.md | 1 | `v1_validation:by_config.A.all.ED_hd95_mm_mean (mm3->mL)` |
| 0.097 | DEFENSE_GUIDE.md | 6 | `v1_test:by_config.A.complete.ET_iou_std` |
| 0.100 | DEFENSE_GUIDE.md | 14 | `evidence:v2.configs.A.matched_lesions (mm3->mL)` |
| 0.105 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.student_by_condition.missing_T2_FLAIR.ED` |
| 0.108 | DEFENSE_GUIDE.md | 5 | `v1_validation:by_config.B.all.WT_lesion_fp_mean (mm3->mL)` |
| 0.117 | DEFENSE_GUIDE.md | 1 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ET` |
| 0.118 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_by_condition.missing_T2_FLAIR.ET` |
| 0.126 | DEFENSE_GUIDE.md | 1 | `deck_assets:images.eq_lgrm_gate.px[1] (mm3->mL)` |
| 0.1284 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.configs.A.class_mean_dice` |
| 0.1292 | DEFENSE_GUIDE.md | 3 | `evidence:v1.test.configs.B.class_mean_dice` |
| 0.1305 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.configs.C_core50_edema250.class_mean_dice` |
| 0.1334 | DEFENSE_GUIDE.md | 1 | `v2:by_config.A.missing_T1Gd.class_mean_dice_mean` |
| 0.1336 | DEFENSE_GUIDE.md | 1 | `v2:by_config.B.missing_T1Gd.class_mean_dice_mean` |
| 0.149 | DEFENSE_GUIDE.md | 1 | `evidence:baseline.student_by_condition.missing_T1_FLAIR.ET` |
| 0.155 | DEFENSE_GUIDE.md | 5 | `evidence:selection.last_macro` |
| 0.157 | DEFENSE_GUIDE.md | 4 | `v1_test:by_config.A.complete.ET_dice_std` |
| 0.159 | DEFENSE_GUIDE.md | 3 | `v1_test:by_config.A.complete.ET_lesion_recall_mean` |
| 0.160 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_complete_macro` |
| 0.163 | DEFENSE_GUIDE.md | 5 | `evidence:baseline.student_by_condition.missing_T1_T1Gd_FLAIR.ED` |
| 0.164 | DEFENSE_GUIDE.md | 8 | `evidence:v2.configs.A.class_mean_dice` |
| 0.1640 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.A.class_mean_dice` |
| 0.1647 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.B.class_mean_dice` |
| 0.174 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_by_condition.missing_T1_FLAIR.ED` |
| 0.181 | DEFENSE_GUIDE.md | 1 | `evidence:selection.best_macro` |
| 0.182 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.student_by_condition.missing_T1Gd_FLAIR.ED` |
| 0.188 | DEFENSE_GUIDE.md | 20 | `evidence:training.student.best_val_dice` |
| 0.189 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_by_condition.missing_FLAIR.ED` |
| 0.19 | DEFENSE_GUIDE.md | 59 | `evidence:training.student.best_val_dice` |
| 0.1945 | DEFENSE_GUIDE.md | 4 | `v1_validation:by_config.C_core0_edema250.all.ED_iou_mean` |
| 0.1957 | DEFENSE_GUIDE.md | 1 | `v2:by_config.B.complete.class_mean_dice_mean` |
| 0.197 | DEFENSE_GUIDE.md | 4 | `evidence:training.student.best_epoch_per_class.NET` |
| 0.201 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.teacher_complete_macro` |
| 0.207 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_by_condition.missing_T1.ET` |
| 0.212 | DEFENSE_GUIDE.md | 13 | `evidence:baseline.student_by_condition.complete.ET` |
| 0.215 | DEFENSE_GUIDE.md | 16 | `evidence:baseline.student_by_condition.missing_T1_T2.ET` |
| 0.220 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.student_by_condition.missing_T2.ET` |
| 0.232 | DEFENSE_GUIDE.md | 10 | `evidence:baseline.teacher_complete.ET` |
| 0.25 | DEFENSE_GUIDE.md | 67 | `evidence:baseline.student_by_condition.missing_T2.ED` |
| 0.251 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.student_by_condition.missing_T2.ED` |
| 0.261 | DEFENSE_GUIDE.md | 3 | `evidence:baseline.student_by_condition.missing_T1Gd.ED` |
| 0.263 | DEFENSE_GUIDE.md | 5 | `evidence:baseline.student_by_condition.missing_T1_T2.ED` |
| 0.265 | DEFENSE_GUIDE.md | 13 | `evidence:baseline.student_by_condition.missing_T1_T1Gd.ED` |
| 0.269 | DEFENSE_GUIDE.md | 5 | `evidence:baseline.student_by_condition.complete.ED` |
| 0.283 | DEFENSE_GUIDE.md | 11 | `evidence:training.student.train_loss_first_last[1] (mm3->mL)` |
| 0.291 | DEFENSE_GUIDE.md | 16 | `evidence:baseline.student_by_condition.missing_T1Gd_T2.ED` |
| 0.364 | DEFENSE_GUIDE.md | 1 | `evidence:baseline.teacher_complete.ED` |
| 0.369 | DEFENSE_GUIDE.md | 1 | `figure_cases:fig6[0].WT_dice` |
| 0.37 | DEFENSE_GUIDE.md | 20 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.372 | DEFENSE_GUIDE.md | 1 | `extra:gate_presence.NET.min` |
| 0.399 | DEFENSE_GUIDE.md | 3 | `evidence:v2.secondary_case_level.WT_dice.ci_high (x100 %)` |
| 0.3992 | DEFENSE_GUIDE.md | 1 | `v2:by_config.A.all.WT_precision_mean` |
| 0.4 | DEFENSE_GUIDE.md | 134 | `evidence:baseline.teacher_complete.ED` |
| 0.4025 | DEFENSE_GUIDE.md | 1 | `v2:by_config.B.all.WT_precision_mean` |
| 0.4160 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.A.WT_dice` |
| 0.4186 | DEFENSE_GUIDE.md | 3 | `evidence:v2.configs.B.WT_dice` |
| 0.440 | DEFENSE_GUIDE.md | 2 | `evidence:compute.feasibility_probe.results[2].rss_before_mb (mm3->mL)` |
| 0.45 | DEFENSE_GUIDE.md | 11 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[2].gt_voxels_by_class.ET (mm3->mL)` |
| 0.5 | DEFENSE_GUIDE.md | 166 | `evidence:training.teacher.sec_per_epoch_min_max[0] (mm3->mL)` |
| 0.508 | DEFENSE_GUIDE.md | 6 | `evidence:v2.primary.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.5083 | DEFENSE_GUIDE.md | 2 | `v2:by_config.A.all.WT_recall_mean` |
| 0.51 | DEFENSE_GUIDE.md | 8 | `evidence:v2.primary.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.522 | DEFENSE_GUIDE.md | 6 | `evidence:v2.configs.A.WT_lesion_recall` |
| 0.565 | DEFENSE_GUIDE.md | 1 | `extra:gate_presence.ED.max` |
| 0.572 | DEFENSE_GUIDE.md | 1 | `extra:gate_presence.ET.min` |
| 0.615 | DEFENSE_GUIDE.md | 17 | `evidence:v1.validation.configs.A.WT_lesion_recall` |
| 0.67 | DEFENSE_GUIDE.md | 8 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.73 | DEFENSE_GUIDE.md | 3 | `evidence:v1.test.C_vs_A.WT_recall.mean_diff (x100 %)` |
| 0.736 | DEFENSE_GUIDE.md | 5 | `figure_cases:fig7.A_WT_dice` |
| 0.745 | DEFENSE_GUIDE.md | 1 | `figure_cases:fig7.C_WT_dice` |
| 0.749 | DEFENSE_GUIDE.md | 6 | `evidence:v2.primary.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.75 | DEFENSE_GUIDE.md | 10 | `evidence:v2.primary.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.8 | DEFENSE_GUIDE.md | 38 | `evidence:baseline.teacher_complete.NET (x100 %)` |
| 0.89 | DEFENSE_GUIDE.md | 1 | `extra:parameters.per_adapter_M` |
| 1 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 603 | `evidence:dataset.labels_observed[1]` |
| 1.01 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.ci_low (mm3->mL)` |
| 1.076 | DEFENSE_GUIDE.md | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED (mm3->mL)` |
| 1.08 | DEFENSE_GUIDE.md | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED (mm3->mL)` |
| 1.3 | DEFENSE_GUIDE.md | 13 | `evidence:compute.feasibility_probe.results[2].forward_student_s` |
| 1.37 | DEFENSE_GUIDE.md | 16 | `evidence:v2.primary.WT_hd95_mm.mean_diff` |
| 1.60 | DEFENSE_GUIDE.md | 14 | `evidence:v1.test.C_vs_A.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 1.7 | DEFENSE_GUIDE.md | 44 | `v1_validation:by_config.A.all.NET_lesion_fn_std` |
| 1.75 | DEFENSE_GUIDE.md | 1 | `extra:parameters.active_per_forward_M` |
| 1.95 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.C_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 02 | DEFENSE_GUIDE.md | -- | allowed: project id Prj-02 |
| 2 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 405 | `evidence:dataset.checks[0] (mm3->mL)` |
| 2.1 | DEFENSE_GUIDE.md | 42 | `evidence:compute.v1_refinement_latency_s_mean` |
| 2.2 | DEFENSE_GUIDE.md | 36 | `evidence:training.adapter_usage.total (mm3->mL)` |
| 2.39 | DEFENSE_GUIDE.md | 4 | `evidence:v1.test.C_vs_A.WT_fp_volume_mm3.ci_low (mm3->mL)` |
| 2.74 | DEFENSE_GUIDE.md | 2 | `evidence:v2.primary.WT_hd95_mm.ci_low` |
| 3 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 99 | `evidence:dataset.labels_observed[3]` |
| 3.1 | DEFENSE_GUIDE.md | 1 | `evidence:compute.patch_benchmark[0].mean_step_seconds` |
| 3.2 | DEFENSE_GUIDE.md | 8 | `v2:by_config.A.all.NET_lesion_fn_mean` |
| 3.3 | DEFENSE_GUIDE.md | 36 | `v1_validation:by_config.A.all.NET_fn_volume_mm3_std (mm3->mL)` |
| 4 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 239 | `evidence:baseline.student_by_condition.complete.n_present` |
| 5 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 122 | `evidence:v1.validation.selection_trace[5].order` |
| 5.0 | DEFENSE_GUIDE.md | 62 | `evidence:v1.validation.selection_trace[5].order` |
| 5.2 | DEFENSE_GUIDE.md | 4 | `evidence:compute.feasibility_probe.results[4].rss_after_forward_mb (mm3->mL)` |
| 6 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 87 | `evidence:selection.n_patients` |
| 6.3 | DEFENSE_GUIDE.md | 1 | `extra:v2.gt_lesions_per_case` |
| 6.97 | DEFENSE_GUIDE.md | 1 | `figure_cases:fig8.B_fp_mL` |
| 7 | DEFENSE_GUIDE.md | 212 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED (x100 %)` |
| 7.10 | DEFENSE_GUIDE.md | -- | allowed: paper parameter count |
| 8 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 1365 | `evidence:training.student.val_dice_first (x100 %)` |
| 8.6 | DEFENSE_GUIDE.md | 14 | `evidence:compute.patch_benchmark[1].mean_step_seconds` |
| 9 | DEFENSE_GUIDE.md | 140 | `evidence:training.student.best_epoch_per_class.ET (x100 %)` |
| 10 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 181 | `evidence:baseline.patients_with_net_gt_complete[2][1] (mm3->mL)` |
| 10.13 | DEFENSE_GUIDE.md | 1 | `figure_cases:fig8.A_fp_mL` |
| 11 | DEFENSE_GUIDE.md | 62 | `evidence:training.teacher.epochs` |
| 12 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 95 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ET (x100 %)` |
| 13 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 463 | `evidence:training.student.best_epoch_index` |
| 13.2 | DEFENSE_GUIDE.md | 17 | `evidence:v2.primary.WT_n_pred_lesions.ci_high` |
| 13.3 | DEFENSE_GUIDE.md | 20 | `v1_validation:by_config.A.missing_T1Gd.ED_lesion_recall_std (x100 %)` |
| 14 | DEFENSE_GUIDE.md | 151 | `evidence:v1.validation.configs.A.class_mean_dice (x100 %)` |
| 14.1 | DEFENSE_GUIDE.md | 18 | `evidence:v1.validation.configs.C_core0_edema1000.class_mean_dice (x100 %)` |
| 15 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 94 | `evidence:training.summary_corrected.gate_result.n_pilot_steps` |
| 16 | DEFENSE_GUIDE.md | 774 | `evidence:training.student.epochs` |
| 17 | DEFENSE_GUIDE.md | 75 | `evidence:baseline.student_by_condition.missing_T1_FLAIR.ED (x100 %)` |
| 18 | DEFENSE_GUIDE.md | 60 | `evidence:baseline.student_by_condition.missing_T1Gd_FLAIR.ED (x100 %)` |
| 18.6 | DEFENSE_GUIDE.md | 4 | `evidence:v2.primary.WT_n_pred_lesions.mean_diff` |
| 19 | DEFENSE_GUIDE.md | 85 | `evidence:training.student.best_val_dice (x100 %)` |
| 20 | DEMO_SCRIPT.md | 116 | `evidence:training.student.best_epoch_per_class.NET (x100 %)` |
| 20.658 | DEFENSE_GUIDE.md | 4 | `evidence:v2.configs.A.WT_fn_volume_mm3 (mm3->mL)` |
| 20.7 | DEFENSE_GUIDE.md | 7 | `evidence:baseline.student_by_condition.missing_T1.ET (x100 %)` |
| 21.9 | DEFENSE_GUIDE.md | 20 | `evidence:compute.patch_benchmark[2].mean_step_seconds` |
| 24 | DEFENSE_GUIDE.md | 97 | `evidence:dataset.split_counts[1]` |
| 24.3 | DEFENSE_GUIDE.md | 13 | `evidence:baseline.teacher_complete.latency_s` |
| 24.8 | DEFENSE_GUIDE.md | 9 | `evidence:v2.primary.WT_n_pred_lesions.ci_low` |
| 24.98 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.configs.C_core50_edema250.WT_fp_volume_mm3 (mm3->mL)` |
| 25 | DEFENSE_GUIDE.md | 61 | `evidence:baseline.student_by_condition.missing_T2.ED (x100 %)` |
| 26 | DEFENSE_GUIDE.md | 588 | `evidence:baseline.student_by_condition.missing_T1Gd.ED (x100 %)` |
| 26.25 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.configs.B.WT_fp_volume_mm3 (mm3->mL)` |
| 26.92 | DEFENSE_GUIDE.md | 4 | `evidence:v1.test.configs.A.WT_fp_volume_mm3 (mm3->mL)` |
| 27.5 | DEFENSE_GUIDE.md | 12 | `evidence:baseline.student_by_condition.missing_T1Gd_T2_FLAIR.latency_s` |
| 27.6 | DEFENSE_GUIDE.md | 6 | `v1_validation:by_config.C_core0_edema1000.all.ED_dice_mean (x100 %)` |
| 27.7 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 4 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.latency_s` |
| 28 | DEFENSE_GUIDE.md | 74 | `evidence:baseline.student_by_condition.missing_T1.ED (x100 %)` |
| 28.1 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.student_by_condition.missing_T2_FLAIR.latency_s` |
| 28.3 | DEMO_SCRIPT.md | 16 | `evidence:baseline.student_by_condition.missing_T1.ED (x100 %)` |
| 28.6 | DEFENSE_GUIDE.md | 19 | `evidence:baseline.student_by_condition.missing_T2.latency_s` |
| 29.0 | DEFENSE_GUIDE.md | 17 | `evidence:baseline.student_by_condition.missing_T1_T2.latency_s` |
| 29.1 | DEMO_SCRIPT.md | 20 | `evidence:baseline.student_by_condition.missing_T1Gd_T2.ED (x100 %)` |
| 29.3 | DEFENSE_GUIDE.md | 9 | `evidence:baseline.student_by_condition.missing_T1_T1Gd_T2.latency_s` |
| 29.5 | DEFENSE_GUIDE.md | 10 | `evidence:baseline.student_by_condition.missing_T1_T1Gd_FLAIR.latency_s` |
| 29.7 | DEFENSE_GUIDE.md | 7 | `evidence:baseline.student_by_condition.missing_T1Gd.latency_s` |
| 29.9 | DEFENSE_GUIDE.md | 4 | `evidence:baseline.student_by_condition.missing_T1_FLAIR.latency_s` |
| 30 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 178 | `evidence:baseline.student_by_condition.complete.latency_s` |
| 30.0 | DEFENSE_GUIDE.md | 22 | `evidence:baseline.student_by_condition.missing_T1.latency_s` |
| 30.1 | DEFENSE_GUIDE.md | 17 | `evidence:baseline.student_by_condition.missing_FLAIR.latency_s` |
| 30.3 | DEFENSE_GUIDE.md | 33 | `evidence:baseline.student_by_condition.complete.latency_s` |
| 30.9 | DEFENSE_GUIDE.md | 10 | `evidence:baseline.student_by_condition.missing_T1_T1Gd.latency_s` |
| 31 | DEFENSE_GUIDE.md | 82 | `evidence:baseline.student_by_condition.missing_T1_T1Gd.latency_s` |
| 32 | DEFENSE_GUIDE.md | 65 | `evidence:v1.test.configs.A.WT_dice (x100 %)` |
| 32.4 | DEMO_SCRIPT.md | 12 | `evidence:compute.http_verification.missing_T1Gd.voxel_counts.ED (mm3->mL)` |
| 33.092 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.B.WT_fp_volume_mm3 (mm3->mL)` |
| 33.8 | DEFENSE_GUIDE.md | 3 | `evidence:v2.configs.A.WT_fp_volume_mm3 (mm3->mL)` |
| 33.840 | DEFENSE_GUIDE.md | 3 | `evidence:v2.configs.A.WT_fp_volume_mm3 (mm3->mL)` |
| 34 | DEFENSE_GUIDE.md | 61 | `evidence:v1.validation.configs.C_core0_edema250.WT_fp_volume_mm3 (mm3->mL)` |
| 39 | DEFENSE_GUIDE.md | 34 | `evidence:dataset.split_counts[2]` |
| 40 | DEFENSE_GUIDE.md | 54 | `evidence:v1.validation.configs.A.gt_lesions` |
| 42 | DEFENSE_GUIDE.md | 73 | `evidence:v1.test.C_vs_A.WT_lesion_tp.mean_diff (x100 %)` |
| 43 | DEFENSE_GUIDE.md | 5 | `evidence:v2.secondary_case_level.WT_dice.n_higher` |
| 45 | DEFENSE_GUIDE.md | 20 | `evidence:v1.test.configs.C_core50_edema250.matched_lesions` |
| 46 | DEFENSE_GUIDE.md | 16 | `evidence:baseline.patients_with_net_gt_complete[1][1]` |
| 47 | DEFENSE_GUIDE.md | 49 | `v1_validation:by_config.A.all.ED_recall_mean (x100 %)` |
| 50 | DEFENSE_GUIDE.md | 40 | `evidence:v1.frozen_selection_file.selected.config.core_min_volume_mm3` |
| 52 | DEFENSE_GUIDE.md | 173 | `evidence:v2.n_cases` |
| 53.1 | DEFENSE_GUIDE.md | 3 | `evidence:compute.feasibility_probe.results[4].total_s` |
| 56 | DEFENSE_GUIDE.md | 22 | `evidence:v1.test.configs.A.matched_lesions` |
| 57.9 | DEFENSE_GUIDE.md | 1 | `figure_cases:fig6[0].WT_fp_mL` |
| 64 | DEFENSE_GUIDE.md | 7 | `evidence:training.summary_corrected.patch_size` |
| 65 | DEFENSE_GUIDE.md | 6 | `evidence:v1.lost_lesions_file.cases[3].lesions_overlapped_by_A_but_not_by_selected[0].covering_components[0].volume_mm3` |
| 65.8 | DEFENSE_GUIDE.md | 13 | `evidence:v1.test.configs.C_core50_edema250.WT_hd95_mm` |
| 68.7 | DEFENSE_GUIDE.md | 2 | `evidence:v1.test.configs.B.WT_hd95_mm` |
| 71.79 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.B.WT_hd95_mm` |
| 72.5 | DEFENSE_GUIDE.md | 4 | `evidence:v1.test.configs.A.WT_hd95_mm` |
| 73.16 | DEFENSE_GUIDE.md | 2 | `evidence:v2.configs.A.WT_hd95_mm` |
| 80.5 | DEFENSE_GUIDE.md | 1 | `v2:by_config.B.all.WT_n_pred_lesions_mean` |
| 84 | DEFENSE_GUIDE.md | 17 | `evidence:v1.test.C_vs_A.WT_n_pred_lesions.mean_diff` |
| 00090 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | -- | allowed: patient id |
| 90 | DEMO_SCRIPT.md | 2 | `v1_validation:by_config.A.complete.ED_hd95_mm_mean` |
| 94 | DEFENSE_GUIDE.md | 17 | `v1_validation:by_config.A.all.ED_lesion_tp_mean (x100 %)` |
| 95 | DEFENSE_GUIDE.md | 3 | `v1_test:by_config.B.all.WT_lesion_fp_mean` |
| 00096 | DEFENSE_GUIDE.md | -- | allowed: patient id (lost-lesion audit) |
| 96 | DEFENSE_GUIDE.md | 7 | `evidence:v1.test.C_vs_A.WT_n_pred_lesions.ci_low` |
| 97 | DEFENSE_GUIDE.md | 3 | `v1_test:by_config.B.all.WT_n_pred_lesions_mean` |
| 97.2 | DEFENSE_GUIDE.md | 2 | `v2:by_config.A.all.WT_lesion_fp_mean` |
| 97.5 | DEFENSE_GUIDE.md | 1 | `v1_test:by_config.B.all.WT_n_pred_lesions_mean` |
| 97.8 | DEFENSE_GUIDE.md | 2 | `v1_test:by_config.B.complete.WT_lesion_fp_mean` |
| 99 | DEFENSE_GUIDE.md | 2 | `v2:by_config.A.all.ED_lesion_fp_mean` |
| 99.1 | DEFENSE_GUIDE.md | 1 | `v2:by_config.A.all.WT_n_pred_lesions_mean` |
| 00100 | DEMO_SCRIPT.md | -- | allowed: patient id (portable demo sample) |
| 100 | DEFENSE_GUIDE.md | 140 | `evidence:dataset.labels_observed[1] (x100 %)` |
| 104 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[2].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ED` |
| 00106 | DEFENSE_GUIDE.md | -- | allowed: patient id |
| 111 | DEFENSE_GUIDE.md | 7 | `v1_validation:by_config.B.all.ED_n_pred_lesions_mean` |
| 111.1 | DEFENSE_GUIDE.md | 1 | `v1_test:by_config.A.all.WT_n_pred_lesions_mean` |
| 114 | DEFENSE_GUIDE.md | 4 | `evidence:v1.lost_lesions_file.cases[3].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ED` |
| 120 | DEMO_SCRIPT.md | 1 | `v1_test:by_config.A.complete.WT_n_pred_lesions_mean` |
| 00124 | DEFENSE_GUIDE.md | -- | allowed: patient id |
| 128 | DEFENSE_GUIDE.md | 15 | `evidence:v1.lost_lesions_file.cases[0].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 137 | DEFENSE_GUIDE.md | 7 | `evidence:dataset.split_counts[0]` |
| 00139 | DEFENSE_GUIDE.md | -- | allowed: patient id (lost-lesion audit) |
| 00140 | DEFENSE_GUIDE.md | -- | allowed: patient id |
| 142 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.demo_sample_00090_complete.ED_fn_volume_mm3` |
| 146 | DEFENSE_GUIDE.md | 2 | `evidence:training.adapter_usage.min` |
| 147 | DEFENSE_GUIDE.md | 1 | `evidence:training.adapter_usage.max` |
| 155 | DEFENSE_GUIDE.md | 4 | `evidence:training.teacher.train_loss_first_last[0] (x100 %)` |
| 160 | DEFENSE_GUIDE.md | 1 | `evidence:compute.feasibility_probe.results[4].shape[0]` |
| 00164 | DEFENSE_GUIDE.md | -- | allowed: patient id |
| 168 | DEFENSE_GUIDE.md | 1 | `evidence:compute.feasibility_probe.results[4].shape[2]` |
| 178 | DEFENSE_GUIDE.md | 9 | `evidence:v1.test.configs.A.gt_lesions` |
| 192 | DEFENSE_GUIDE.md | 18 | `evidence:compute.feasibility_probe.results[4].shape[1]` |
| 200 | DEFENSE_GUIDE.md | 60 | `evidence:dataset.n_patients` |
| 201 | DEFENSE_GUIDE.md | 5 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[1].covering_components[0].volume_mm3` |
| 00206 | DEFENSE_GUIDE.md | -- | allowed: patient id (lost-lesion audit) |
| 242 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[3].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ET` |
| 250 | DEFENSE_GUIDE.md | 25 | `evidence:v1.frozen_selection_file.selected.config.edema_min_volume_mm3` |
| 253 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[3].gt_voxels_by_class.ED` |
| 256 | DEFENSE_GUIDE.md | -- | allowed: SHA-256 |
| 317 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[3].gt_voxels_by_class.ET` |
| 326 | DEFENSE_GUIDE.md | 4 | `evidence:v2.configs.A.gt_lesions` |
| 352 | DEFENSE_GUIDE.md | 5 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ED` |
| 401 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[3].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 421 | DEFENSE_GUIDE.md | 4 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ET` |
| 436 | DEFENSE_GUIDE.md | 5 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 445 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[2].gt_voxels_by_class.ET` |
| 503 | DEFENSE_GUIDE.md | -- | allowed: HTTP status code of the whole-body endpoint (oncoscope/api/main.py) |
| 535 | DEFENSE_GUIDE.md | 3 | `evidence:v1.lost_lesions_file.cases[2].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ET` |
| 548 | DEFENSE_GUIDE.md | 4 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ET` |
| 557 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[2].gt_voxels_by_class.ED` |
| 570 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[3].gt_volume_mm3` |
| 639 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[2].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 773 | DEFENSE_GUIDE.md | 4 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 1000 | DEFENSE_GUIDE.md | 9 | `evidence:v1.test.C_vs_A.lost_lesions[2].baseline_matched (x100 %)` |
| 1002 | DEFENSE_GUIDE.md | 2 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[2].gt_volume_mm3` |
| 1076 | DEFENSE_GUIDE.md | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED` |
| 1624 | DEFENSE_GUIDE.md | 5 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_volume_mm3` |
| 2002 | DEFENSE_GUIDE.md | 1 | `evidence:dataset.checks[0]` |
| 2026 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | -- | allowed: year / course |
| 2091 | DEFENSE_GUIDE.md | -- | allowed: roll number 23i-2091 |
| 2192 | DEFENSE_GUIDE.md | 1 | `evidence:training.adapter_usage.total` |
| 2609 | DEFENSE_GUIDE.md | -- | allowed: roll number 23i-2609 |
| 3162 | DEFENSE_GUIDE.md | 2 | `figure_cases:fig8.removed_vox_total` |
| 3470 | DEFENSE_GUIDE.md | -- | allowed: CPU model i5-3470 |
| 9857 | DEFENSE_GUIDE.md | 2 | `evidence:baseline.patients_with_net_gt_complete[2][1]` |
| 10000 | DEFENSE_GUIDE.md | 59 | `evidence:v2.configs.A.matched_lesions (x100 %)` |
| 28335 | DEFENSE_GUIDE.md, DEMO_SCRIPT.md | 3 | `evidence:baseline.demo_sample_00090_complete.ED_fp_volume_mm3` |
| 32381 | DEMO_SCRIPT.md | 1 | `evidence:compute.http_verification.missing_T1Gd.voxel_counts.ED` |
