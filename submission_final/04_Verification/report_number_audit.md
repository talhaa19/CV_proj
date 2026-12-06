# Report number audit

Every number in `01_Report/main.tex` (prose, captions, hand-written tables) looked up in the artifacts.
Generated tables (`tables/tab_*.tex`) are written by `make_tables.py` directly from the artifacts.

Numbers checked: 198; unmatched: 0

| Number | Artifact hits | First match / reason |
|---|---|---|
| 0 | 19316 | `evidence:dataset.n_patients (mm3->mL)` |
| 0.000 | 11610 | `evidence:dataset.checks[1]` |
| 0.0002 | 414 | `evidence:training.student.best_val_dice (mm3->mL)` |
| 0.0003 | 585 | `evidence:training.student.best_epoch_per_class.ED (mm3->mL)` |
| 0.0004 | 98 | `evidence:baseline.teacher_complete.ED (mm3->mL)` |
| 0.0007 | 52 | `evidence:v2.primary.class_mean_dice.mean_diff` |
| 0.0008 | 26 | `evidence:v1.test.B_vs_A.class_mean_dice.mean_diff` |
| 0.001 | 502 | `evidence:dataset.labels_observed[1] (mm3->mL)` |
| 0.0010 | 140 | `evidence:dataset.labels_observed[1] (mm3->mL)` |
| 0.0012 | 14 | `evidence:training.teacher.train_loss_first_last[1] (mm3->mL)` |
| 0.0014 | 48 | `evidence:v1.test.B_vs_A.class_mean_dice.ci_high` |
| 0.0020 | 74 | `evidence:dataset.labels_observed[2] (mm3->mL)` |
| 0.0031 | 5 | `evidence:v1.test.C_vs_A.class_mean_dice.ci_high` |
| 0.004 | 235 | `evidence:baseline.student_by_condition.complete.n_present (mm3->mL)` |
| 0.030 | 25 | `evidence:baseline.student_by_condition.complete.latency_s (mm3->mL)` |
| 0.07 | 105 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED` |
| 0.077 | 23 | `evidence:training.student.val_dice_first` |
| 0.100 | 14 | `evidence:v2.configs.A.matched_lesions (mm3->mL)` |
| 0.1358 | 2 | `evidence:v1.validation.configs.A.class_mean_dice` |
| 0.1378 | 15 | `evidence:v1.validation.configs.C_core0_edema250.class_mean_dice` |
| 0.1408 | 15 | `evidence:v1.validation.configs.C_core0_edema1000.class_mean_dice` |
| 0.144 | 18 | `v1_validation:by_config.A.missing_T1Gd.ED_lesion_recall_mean` |
| 0.155 | 5 | `evidence:selection.last_macro` |
| 0.160 | 2 | `evidence:baseline.student_complete_macro` |
| 0.164 | 8 | `evidence:v2.configs.A.class_mean_dice` |
| 0.1640 | 2 | `evidence:v2.configs.A.class_mean_dice` |
| 0.181 | 1 | `evidence:selection.best_macro` |
| 0.185 | 14 | `v1_validation:by_config.A.all.ET_dice_std` |
| 0.188 | 20 | `evidence:training.student.best_val_dice` |
| 0.19 | 59 | `evidence:training.student.best_val_dice` |
| 0.197 | 4 | `evidence:training.student.best_epoch_per_class.NET` |
| 0.201 | 4 | `evidence:baseline.teacher_complete_macro` |
| 0.21 | 50 | `evidence:baseline.student_by_condition.complete.ET` |
| 0.25 | 67 | `evidence:baseline.student_by_condition.missing_T2.ED` |
| 0.327 | 4 | `v1_test:by_config.A.complete.WT_dice_mean` |
| 0.369 | 1 | `figure_cases:fig6[0].WT_dice` |
| 0.372 | 1 | `extra:gate_presence.NET.min` |
| 0.399 | 3 | `evidence:v2.secondary_case_level.WT_dice.ci_high (x100 %)` |
| 0.4 | 132 | `evidence:baseline.teacher_complete.ED` |
| 0.414 | 2 | `v2:by_config.A.complete.WT_dice_mean` |
| 0.440 | 2 | `evidence:compute.feasibility_probe.results[2].rss_before_mb (mm3->mL)` |
| 0.49 | 10 | `evidence:v1.test.configs.C_core50_edema250.WT_lesion_recall` |
| 0.5 | 165 | `evidence:training.teacher.sec_per_epoch_min_max[0] (mm3->mL)` |
| 0.508 | 6 | `evidence:v2.primary.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.51 | 8 | `evidence:v2.primary.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.52 | 15 | `evidence:v2.configs.A.WT_lesion_recall` |
| 0.522 | 6 | `evidence:v2.configs.A.WT_lesion_recall` |
| 0.565 | 1 | `extra:gate_presence.ED.max` |
| 0.572 | 1 | `extra:gate_presence.ET.min` |
| 0.615 | 17 | `evidence:v1.validation.configs.A.WT_lesion_recall` |
| 0.67 | 8 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.73 | 3 | `evidence:v1.test.C_vs_A.WT_recall.mean_diff (x100 %)` |
| 0.736 | 1 | `figure_cases:fig7.A_WT_dice` |
| 0.74 | 1 | `figure_cases:fig7.A_WT_dice` |
| 0.745 | 1 | `figure_cases:fig7.C_WT_dice` |
| 0.749 | 6 | `evidence:v2.primary.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.75 | 10 | `evidence:v2.primary.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.8 | 38 | `evidence:baseline.teacher_complete.NET (x100 %)` |
| 0.89 | 1 | `extra:parameters.per_adapter_M` |
| 0.93 | 2 | `evidence:v2.by_condition.complete.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.94 | 11 | `v1_validation:by_config.A.all.ED_lesion_tp_mean` |
| 0.97 | -- | allowed: LaTeX figure width |
| 1 | 589 | `evidence:dataset.labels_observed[1]` |
| 1.076 | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED (mm3->mL)` |
| 1.08 | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED (mm3->mL)` |
| 1.155 | 2 | `evidence:training.teacher.train_loss_first_last[1]` |
| 1.165 | 2 | `evidence:training.teacher.val_loss_first_last[1]` |
| 1.3 | 13 | `evidence:compute.feasibility_probe.results[2].forward_student_s` |
| 1.552 | 4 | `evidence:training.teacher.train_loss_first_last[0]` |
| 1.6 | 30 | `evidence:training.teacher.train_loss_first_last[0]` |
| 1.7 | 43 | `v1_validation:by_config.A.all.NET_lesion_fn_std` |
| 1.75 | 1 | `extra:parameters.active_per_forward_M` |
| 1.95 | 2 | `evidence:v1.test.C_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 02 | -- | allowed: project id Prj-02 |
| 2 | 391 | `evidence:dataset.checks[0] (mm3->mL)` |
| 2.1 | 42 | `evidence:compute.v1_refinement_latency_s_mean` |
| 2.15 | 7 | `v1_validation:by_config.C_core0_edema1000.all.WT_lesion_fn_std` |
| 2.2 | 36 | `evidence:training.adapter_usage.total (mm3->mL)` |
| 3 | 98 | `evidence:dataset.labels_observed[3]` |
| 3.1 | 1 | `evidence:compute.patch_benchmark[0].mean_step_seconds` |
| 3.2 | 8 | `v2:by_config.A.all.NET_lesion_fn_mean` |
| 3.3 | 36 | `v1_validation:by_config.A.all.NET_fn_volume_mm3_std (mm3->mL)` |
| 4 | 237 | `evidence:baseline.student_by_condition.complete.n_present` |
| 5 | 118 | `evidence:v1.validation.selection_trace[5].order` |
| 5.0 | 60 | `evidence:v1.validation.selection_trace[5].order` |
| 5.2 | 4 | `evidence:compute.feasibility_probe.results[4].rss_after_forward_mb (mm3->mL)` |
| 6 | 86 | `evidence:selection.n_patients` |
| 6.3 | 1 | `extra:v2.gt_lesions_per_case` |
| 6.7 | 4 | `evidence:v1.test.C_vs_A.WT_hd95_mm.mean_diff` |
| 6.97 | 1 | `figure_cases:fig8.B_fp_mL` |
| 7 | 212 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED (x100 %)` |
| 7.10 | -- | allowed: paper parameter count |
| 08 | -- | allowed: UTC hour of the v1 freeze (selected.json) |
| 8 | 1365 | `evidence:training.student.val_dice_first (x100 %)` |
| 8.6 | 14 | `evidence:compute.patch_benchmark[1].mean_step_seconds` |
| 09 | -- | allowed: UTC hour of the v2 pre-registration commit and run (summary.json) |
| 9 | 140 | `evidence:training.student.best_epoch_per_class.ET (x100 %)` |
| 10 | 181 | `evidence:baseline.patients_with_net_gt_complete[2][1] (mm3->mL)` |
| 10.13 | 1 | `figure_cases:fig8.A_fp_mL` |
| 11 | 62 | `evidence:training.teacher.epochs` |
| 13 | 463 | `evidence:training.student.best_epoch_index` |
| 13.3 | 20 | `v1_validation:by_config.A.missing_T1Gd.ED_lesion_recall_std (x100 %)` |
| 14 | 151 | `evidence:v1.validation.configs.A.class_mean_dice (x100 %)` |
| 14.1 | 18 | `evidence:v1.validation.configs.C_core0_edema1000.class_mean_dice (x100 %)` |
| 15 | 94 | `evidence:training.summary_corrected.gate_result.n_pilot_steps` |
| 16 | 774 | `evidence:training.student.epochs` |
| 18 | 60 | `evidence:baseline.student_by_condition.missing_T1Gd_FLAIR.ED (x100 %)` |
| 19 | 85 | `evidence:training.student.best_val_dice (x100 %)` |
| 20 | 115 | `evidence:training.student.best_epoch_per_class.NET (x100 %)` |
| 20.7 | 7 | `evidence:baseline.student_by_condition.missing_T1.ET (x100 %)` |
| 21.9 | 20 | `evidence:compute.patch_benchmark[2].mean_step_seconds` |
| 22 | 60 | `evidence:baseline.student_by_condition.missing_T1_T2.ET (x100 %)` |
| 24 | 97 | `evidence:dataset.split_counts[1]` |
| 24.3 | 13 | `evidence:baseline.teacher_complete.latency_s` |
| 25 | 61 | `evidence:baseline.student_by_condition.missing_T2.ED (x100 %)` |
| 26 | 588 | `evidence:baseline.student_by_condition.missing_T1Gd.ED (x100 %)` |
| 27.5 | 12 | `evidence:baseline.student_by_condition.missing_T1Gd_T2_FLAIR.latency_s` |
| 27.7 | 4 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.latency_s` |
| 28 | 74 | `evidence:baseline.student_by_condition.missing_T1.ED (x100 %)` |
| 28.3 | 16 | `evidence:baseline.student_by_condition.missing_T1.ED (x100 %)` |
| 29.1 | 20 | `evidence:baseline.student_by_condition.missing_T1Gd_T2.ED (x100 %)` |
| 30.9 | 10 | `evidence:baseline.student_by_condition.missing_T1_T1Gd.latency_s` |
| 31 | 81 | `evidence:baseline.student_by_condition.missing_T1_T1Gd.latency_s` |
| 32 | 65 | `evidence:v1.test.configs.A.WT_dice (x100 %)` |
| 33.8 | 3 | `evidence:v2.configs.A.WT_fp_volume_mm3 (mm3->mL)` |
| 34 | 59 | `evidence:v1.validation.configs.C_core0_edema250.WT_fp_volume_mm3 (mm3->mL)` |
| 37.2 | 7 | `evidence:compute.v2_inference_latency_s_mean` |
| 39 | 34 | `evidence:dataset.split_counts[2]` |
| 40 | 53 | `evidence:v1.validation.configs.A.gt_lesions` |
| 42 | 72 | `evidence:v1.test.C_vs_A.WT_lesion_tp.mean_diff (x100 %)` |
| 43 | 5 | `evidence:v2.secondary_case_level.WT_dice.n_higher` |
| 45 | 20 | `evidence:v1.test.configs.C_core50_edema250.matched_lesions` |
| 46 | 16 | `evidence:baseline.patients_with_net_gt_complete[1][1]` |
| 47 | 49 | `v1_validation:by_config.A.all.ED_recall_mean (x100 %)` |
| 49 | 6 | `evidence:v1.test.configs.C_core50_edema250.WT_lesion_recall (x100 %)` |
| 50 | 39 | `evidence:v1.frozen_selection_file.selected.config.core_min_volume_mm3` |
| 52 | 173 | `evidence:v2.n_cases` |
| 53.1 | 3 | `evidence:compute.feasibility_probe.results[4].total_s` |
| 53.50 | -- | allowed: paper Table 9 |
| 55 | 20 | `evidence:v1.validation.configs.C_core0_edema1000.WT_lesion_recall (x100 %)` |
| 56 | 22 | `evidence:v1.test.configs.A.matched_lesions` |
| 57.9 | 1 | `figure_cases:fig6[0].WT_fp_mL` |
| 58 | 1 | `figure_cases:fig6[0].WT_fp_mL` |
| 63.43 | -- | allowed: paper Table 9 |
| 64 | 7 | `evidence:training.summary_corrected.patch_size` |
| 68.48 | -- | allowed: paper Table 9 |
| 70.87 | -- | allowed: paper Table 9 |
| 80 | 7 | `v1_validation:by_config.A.complete.WT_hd95_mm_mean` |
| 82 | 9 | `v1_validation:by_config.B.complete.ED_hd95_mm_mean` |
| 84 | 17 | `evidence:v1.test.C_vs_A.WT_n_pred_lesions.mean_diff` |
| 00090 | -- | allowed: patient id |
| 90 | 2 | `v1_validation:by_config.A.complete.ED_hd95_mm_mean` |
| 94 | 16 | `v1_validation:by_config.A.all.ED_lesion_tp_mean (x100 %)` |
| 95 | 3 | `v1_test:by_config.B.all.WT_lesion_fp_mean` |
| 96 | 7 | `evidence:v1.test.C_vs_A.WT_n_pred_lesions.ci_low` |
| 97.2 | 2 | `v2:by_config.A.all.WT_lesion_fp_mean` |
| 98 | 4 | `v1_test:by_config.B.all.ED_n_pred_lesions_mean` |
| 99.1 | 1 | `v2:by_config.A.all.WT_n_pred_lesions_mean` |
| 100 | 140 | `evidence:dataset.labels_observed[1] (x100 %)` |
| 00106 | -- | allowed: patient id |
| 111 | 7 | `v1_validation:by_config.B.all.ED_n_pred_lesions_mean` |
| 120 | 1 | `v1_test:by_config.A.complete.WT_n_pred_lesions_mean` |
| 00124 | -- | allowed: patient id |
| 128 | 15 | `evidence:v1.lost_lesions_file.cases[0].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 137 | 7 | `evidence:dataset.split_counts[0]` |
| 00140 | -- | allowed: patient id |
| 146 | 2 | `evidence:training.adapter_usage.min` |
| 147 | 1 | `evidence:training.adapter_usage.max` |
| 160 | 1 | `evidence:compute.feasibility_probe.results[4].shape[0]` |
| 00164 | -- | allowed: patient id |
| 178 | 9 | `evidence:v1.test.configs.A.gt_lesions` |
| 200 | 60 | `evidence:dataset.n_patients` |
| 201 | 5 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[1].covering_components[0].volume_mm3` |
| 250 | 25 | `evidence:v1.frozen_selection_file.selected.config.edema_min_volume_mm3` |
| 256 | -- | allowed: SHA-256 |
| 283 | 1 | `evidence:training.student.train_loss_first_last[1]` |
| 326 | 4 | `evidence:v2.configs.A.gt_lesions` |
| 352 | 5 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[0].gt_voxels_by_class.ED` |
| 540 | 1 | `evidence:training.teacher.sec_per_epoch_min_max[0]` |
| 620 | 4 | `evidence:training.student.sec_per_epoch_min_max[0]` |
| 681 | 1 | `evidence:training.teacher.sec_per_epoch_min_max[1]` |
| 1000 | 9 | `evidence:v1.test.C_vs_A.lost_lesions[2].baseline_matched (x100 %)` |
| 1155 | 1 | `evidence:training.student.sec_per_epoch_min_max[1]` |
| 1240 | 1 | `evidence:training.student.train_loss_first_last[0]` |
| 1624 | 5 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_volume_mm3` |
| 2002 | 1 | `evidence:dataset.checks[0]` |
| 2018 | -- | allowed: year |
| 2023 | -- | allowed: year |
| 2024 | -- | allowed: year |
| 2026 | -- | allowed: year / course |
| 2091 | -- | allowed: roll number 23i-2091 |
| 2192 | 1 | `evidence:training.adapter_usage.total` |
| 2609 | -- | allowed: roll number 23i-2609 |
| 3162 | 2 | `figure_cases:fig8.removed_vox_total` |
| 3470 | -- | allowed: CPU model i5-3470 |
| 9857 | 2 | `evidence:baseline.patients_with_net_gt_complete[2][1]` |
| 10000 | 59 | `evidence:v2.configs.A.matched_lesions (x100 %)` |
| 20261206 | 1 | `evidence:training.summary_corrected.seed` |
