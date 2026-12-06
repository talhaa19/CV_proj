# Deck number audit

Every number in the slide text and speaker notes of `submission_final/02_Presentation/OncoScope3D_Final_Defense.pptx`, looked up in the artifacts with the same rules as the report audit. Chart series are not listed: `build_deck.js` writes them from `evidence_values.json`, and it fails the build when a summarising sentence on a slide no longer matches the artifacts (its `check()` calls).

Numbers checked: 117; unmatched: 0. Times of day checked: 6; unverified: 0. Commit hashes checked: 3; unknown: 0.

## Times of day

| Slide | Time (UTC) | Source |
|---|---|---|
| 10 | 08:53:41 | `evidence.v1.frozen_selection_file.test_verdict.evaluated_at` = 2026-12-06T08:53:41.127785+00:00 |
| 10 | 09:49:31 | `evidence.v2.preregistration.protocol_committed_at` = 2026-12-06T14:49:31+05:00 |
| 10 | 09:49:55 | `evidence.v2.run[0]` = 2026-12-06T09:49:55.975432+00:00 |
| 10 | 10:30:04 | `evidence.v2.run[1]` = 2026-12-06T10:30:04.100860+00:00 |
| 10 | 10:38:15 | `evidence.commits.2cdfa10.committed` = 2026-12-06T15:38:15+05:00 |
| 10 | 09:49:31 | `evidence.v2.preregistration.protocol_committed_at` = 2026-12-06T14:49:31+05:00 |

## Commits named in the deck

| Hash | Committed | Subject |
|---|---|---|
| 2cdfa10 | 2026-12-06T15:38:15+05:00 | feat(research): protocol v2 result, foreground masking supported (small effect) |
| 698efbe | 2026-12-06T14:49:31+05:00 | feat(research): pre-register protocol v2, foreground masking on 26 untouched patients |
| d2bd26d | 2026-12-06T16:27:56+05:00 | fix(api): delete a study's cached meshes; check mesh requests first |

## Speaking time (TIME lines of the notes)

| Slide | TIME line | Seconds | Words in SAY |
|---|---|---|---|
| 1 | 0:35 (85 words at 140 words per minute) | 35 | 85 |
| 2 | 0:45 (107 words at 140 words per minute) | 45 | 107 |
| 3 | 0:45 (105 words at 140 words per minute) | 45 | 105 |
| 4 | 0:45 (104 words at 140 words per minute) | 45 | 104 |
| 5 | 0:45 (105 words at 140 words per minute) | 45 | 105 |
| 6 | 0:40 (99 words at 140 words per minute) | 40 | 99 |
| 7 | 0:50 (113 words at 140 words per minute) | 50 | 113 |
| 8 | 0:45 (100 words at 140 words per minute) | 45 | 100 |
| 9 | 0:50 (115 words at 140 words per minute) | 50 | 115 |
| 10 | 0:45 (107 words at 140 words per minute) | 45 | 107 |
| 11 | 0:45 (103 words at 140 words per minute) | 45 | 103 |
| 12 | 0:45 (101 words at 140 words per minute), then the live demo, 2:30 (03_Defense/DEMO_SCRIPT.md) | 195 | 101 |
| 13 | 0:45 (108 words at 140 words per minute) | 45 | 108 |
| 14 | Backup only, not presented: show it when asked about the equations or the metrics. | 0 | 100 |
| Total | | 730 (12:10) | 1452 |

## Numbers

| Number | Slides | Artifact hits | First match / reason |
|---|---|---|---|
| 0 | 3, 6, 10, 11, 12, 14 | 19360 | `evidence:dataset.n_patients (mm3->mL)` |
| 0.000 | 6 | 11618 | `evidence:dataset.checks[1]` |
| 0.0001 | 6 | 375 | `evidence:training.student.val_dice_first (mm3->mL)` |
| 0.0004 | 11 | 100 | `evidence:baseline.teacher_complete.ED (mm3->mL)` |
| 0.0007 | 11, 13 | 53 | `evidence:v2.primary.class_mean_dice.mean_diff` |
| 0.0008 | 9 | 26 | `evidence:v1.test.B_vs_A.class_mean_dice.mean_diff` |
| 0.001 | 11 | 505 | `evidence:dataset.labels_observed[1] (mm3->mL)` |
| 0.0010 | 9, 11 | 140 | `evidence:dataset.labels_observed[1] (mm3->mL)` |
| 0.002 | 9, 11 | 326 | `evidence:dataset.labels_observed[2] (mm3->mL)` |
| 0.0020 | 9 | 74 | `evidence:dataset.labels_observed[2] (mm3->mL)` |
| 0.003 | 11 | 90 | `evidence:dataset.labels_observed[3] (mm3->mL)` |
| 0.0031 | 9 | 5 | `evidence:v1.test.C_vs_A.class_mean_dice.ci_high` |
| 0.004 | 11 | 237 | `evidence:baseline.student_by_condition.complete.n_present (mm3->mL)` |
| 0.07 | 11 | 105 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED` |
| 0.100 | 6 | 14 | `evidence:v2.configs.A.matched_lesions (mm3->mL)` |
| 0.16 | 13 | 35 | `evidence:baseline.student_by_condition.missing_T1_T1Gd_FLAIR.ED` |
| 0.160 | 6 | 2 | `evidence:baseline.student_complete_macro` |
| 0.19 | 6 | 59 | `evidence:training.student.best_val_dice` |
| 0.197 | 7 | 4 | `evidence:training.student.best_epoch_per_class.NET` |
| 0.201 | 6 | 4 | `evidence:baseline.teacher_complete_macro` |
| 0.25 | 6 | 67 | `evidence:baseline.student_by_condition.missing_T2.ED` |
| 0.3 | 7 | 629 | `evidence:training.student.train_loss_first_last[1] (mm3->mL)` |
| 0.37 | 7 | 20 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.4 | 7, 11 | 134 | `evidence:baseline.teacher_complete.ED` |
| 0.40 | 7 | 18 | `evidence:v1.lost_lesions_file.cases[3].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3 (mm3->mL)` |
| 0.44 | 7 | 16 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3 (mm3->mL)` |
| 0.5 | 3, 7, 14 | 166 | `evidence:training.teacher.sec_per_epoch_min_max[0] (mm3->mL)` |
| 0.51 | 7, 11 | 8 | `evidence:v2.primary.WT_fp_volume_mm3.ci_high (mm3->mL)` |
| 0.52 | 7 | 15 | `evidence:v2.configs.A.WT_lesion_recall` |
| 0.57 | 7 | 4 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[3].gt_volume_mm3 (mm3->mL)` |
| 0.6 | 7 | 99 | `evidence:training.teacher_probe_row.seconds_per_epoch (mm3->mL)` |
| 0.61 | 7 | 27 | `evidence:v1.validation.configs.A.WT_lesion_recall` |
| 0.67 | 9 | 8 | `evidence:v1.test.B_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 0.7 | 7 | 79 | `evidence:training.teacher.sec_per_epoch_min_max[1] (mm3->mL)` |
| 0.75 | 11 | 10 | `evidence:v2.primary.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 1 | 2, 3, 4, 12, 13, 14 | 603 | `evidence:dataset.labels_observed[1]` |
| 1.08 | 11 | 6 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_voxels_by_class.ED (mm3->mL)` |
| 1.3 | 8 | 13 | `evidence:compute.feasibility_probe.results[2].forward_student_s` |
| 1.7 | 5 | 44 | `v1_validation:by_config.A.all.NET_lesion_fn_std` |
| 1.75 | 5 | 1 | `extra:parameters.active_per_forward_M` |
| 1.95 | 9 | 2 | `evidence:v1.test.C_vs_A.WT_fp_volume_mm3.mean_diff (mm3->mL)` |
| 02 | 1 | -- | allowed: project id Prj-02 |
| 2 | 2, 4, 9, 13, 14 | 405 | `evidence:dataset.checks[0] (mm3->mL)` |
| 2.1 | 8 | 42 | `evidence:compute.v1_refinement_latency_s_mean` |
| 2.2 | 11 | 36 | `evidence:training.adapter_usage.total (mm3->mL)` |
| 3 | 2, 3, 4, 5, 13, 14 | 99 | `evidence:dataset.labels_observed[3]` |
| 3.1 | 5 | 1 | `evidence:compute.patch_benchmark[0].mean_step_seconds` |
| 3.3 | 5 | 36 | `v1_validation:by_config.A.all.NET_fn_volume_mm3_std (mm3->mL)` |
| 4 | 2, 4, 5, 6, 12, 13, 14 | 239 | `evidence:baseline.student_by_condition.complete.n_present` |
| 5 | 2, 5, 9, 13 | 122 | `evidence:v1.validation.selection_trace[5].order` |
| 6 | 6, 7, 10, 14 | 87 | `evidence:selection.n_patients` |
| 6.3 | 7 | 1 | `extra:v2.gt_lesions_per_case` |
| 7 | 6, 7, 9 | 212 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ED (x100 %)` |
| 7.10 | 5 | -- | allowed: paper parameter count |
| 8 | 1, 6, 8, 14 | 1365 | `evidence:training.student.val_dice_first (x100 %)` |
| 9 | 9 | 140 | `evidence:training.student.best_epoch_per_class.ET (x100 %)` |
| 10 | 9, 10 | 181 | `evidence:baseline.patients_with_net_gt_complete[2][1] (mm3->mL)` |
| 11 | 5, 9, 11 | 62 | `evidence:training.teacher.epochs` |
| 12 | 12, 14 | 95 | `evidence:baseline.student_by_condition.missing_T1_T2_FLAIR.ET (x100 %)` |
| 13 | 4, 9, 10, 11, 13 | 463 | `evidence:training.student.best_epoch_index` |
| 13.3 | 5 | 20 | `v1_validation:by_config.A.missing_T1Gd.ED_lesion_recall_std (x100 %)` |
| 14 | 14 | 151 | `evidence:v1.validation.configs.A.class_mean_dice (x100 %)` |
| 14.1 | 5 | 18 | `evidence:v1.validation.configs.C_core0_edema1000.class_mean_dice (x100 %)` |
| 15 | 2, 3, 5, 6, 13, 14 | 94 | `evidence:training.summary_corrected.gate_result.n_pilot_steps` |
| 16 | 5, 14 | 774 | `evidence:training.student.epochs` |
| 18 | 1 | 60 | `evidence:baseline.student_by_condition.missing_T1Gd_FLAIR.ED (x100 %)` |
| 20.7 | 7 | 7 | `evidence:baseline.student_by_condition.missing_T1.ET (x100 %)` |
| 24 | 2, 4, 10 | 97 | `evidence:dataset.split_counts[1]` |
| 26 | 4, 7, 10, 11, 14 | 588 | `evidence:baseline.student_by_condition.missing_T1Gd.ED (x100 %)` |
| 30 | 12 | 178 | `evidence:baseline.student_by_condition.complete.latency_s` |
| 32 | 3, 14 | 65 | `evidence:v1.test.configs.A.WT_dice (x100 %)` |
| 33.8 | 7 | 3 | `evidence:v2.configs.A.WT_fp_volume_mm3 (mm3->mL)` |
| 34 | 8 | 61 | `evidence:v1.validation.configs.C_core0_edema250.WT_fp_volume_mm3 (mm3->mL)` |
| 39 | 4 | 34 | `evidence:dataset.split_counts[2]` |
| 42 | 10, 14 | 73 | `evidence:v1.test.C_vs_A.WT_lesion_tp.mean_diff (x100 %)` |
| 45 | 9 | 20 | `evidence:v1.test.configs.C_core50_edema250.matched_lesions` |
| 52 | 7, 10 | 173 | `evidence:v2.n_cases` |
| 53 | 5 | 13 | `evidence:compute.feasibility_probe.results[4].total_s` |
| 56 | 9 | 22 | `evidence:v1.test.configs.A.matched_lesions` |
| 64 | 4, 5 | 7 | `evidence:training.summary_corrected.patch_size` |
| 76 | 7 | 16 | `evidence:v1.validation.configs.C_core0_edema250.WT_hd95_mm` |
| 79 | 1 | 6 | `evidence:v1.validation.configs.A.WT_hd95_mm` |
| 84 | 5 | 17 | `evidence:v1.test.C_vs_A.WT_n_pred_lesions.mean_diff` |
| 90 | 9 | 2 | `v1_validation:by_config.A.complete.ED_hd95_mm_mean` |
| 94 | 7 | 17 | `v1_validation:by_config.A.all.ED_lesion_tp_mean (x100 %)` |
| 95 | 9, 10, 11, 14 | 3 | `v1_test:by_config.B.all.WT_lesion_fp_mean` |
| 97 | 14 | 3 | `v1_test:by_config.B.all.WT_n_pred_lesions_mean` |
| 98 | 11, 13 | 4 | `v1_test:by_config.B.all.ED_n_pred_lesions_mean` |
| 99 | 7 | 2 | `v2:by_config.A.all.ED_lesion_fp_mean` |
| 99.1 | 7 | 1 | `v2:by_config.A.all.WT_n_pred_lesions_mean` |
| 100 | 11, 13 | 140 | `evidence:dataset.labels_observed[1] (x100 %)` |
| 00106 | 8 | -- | allowed: patient id |
| 00124 | 9 | -- | allowed: patient id |
| 128 | 9 | 15 | `evidence:v1.lost_lesions_file.cases[0].lesions_overlapped_by_A_but_not_by_selected[0].gt_volume_mm3` |
| 137 | 4 | 7 | `evidence:dataset.split_counts[0]` |
| 00140 | 1, 4 | -- | allowed: patient id |
| 146 | 5 | 2 | `evidence:training.adapter_usage.min` |
| 147 | 5 | 1 | `evidence:training.adapter_usage.max` |
| 160 | 5 | 1 | `evidence:compute.feasibility_probe.results[4].shape[0]` |
| 00164 | 7 | -- | allowed: patient id |
| 168 | 5 | 1 | `evidence:compute.feasibility_probe.results[4].shape[2]` |
| 178 | 9 | 9 | `evidence:v1.test.configs.A.gt_lesions` |
| 192 | 5 | 18 | `evidence:compute.feasibility_probe.results[4].shape[1]` |
| 200 | 4 | 60 | `evidence:dataset.n_patients` |
| 201 | 9 | 5 | `evidence:v1.lost_lesions_file.cases[4].lesions_overlapped_by_A_but_not_by_selected[1].covering_components[0].volume_mm3` |
| 326 | 11 | 4 | `evidence:v2.configs.A.gt_lesions` |
| 1000 | 5 | 9 | `evidence:v1.test.C_vs_A.lost_lesions[2].baseline_matched (x100 %)` |
| 1577 | 7 | 1 | `deck_assets:checks.fig6_case1_slice.pred_voxels_on_slice` |
| 1624 | 9 | 5 | `evidence:v1.lost_lesions_file.cases[1].lesions_overlapped_by_A_but_not_by_selected[1].gt_volume_mm3` |
| 2002 | 4 | 1 | `evidence:dataset.checks[0]` |
| 2026 | 1, 3, 10, 14 | -- | allowed: year / course |
| 2091 | 1 | -- | allowed: roll number 23i-2091 |
| 2192 | 5 | 1 | `evidence:training.adapter_usage.total` |
| 2609 | 1 | -- | allowed: roll number 23i-2609 |
| 3470 | 5 | -- | allowed: CPU model i5-3470 |
| 10000 | 10, 14 | 59 | `evidence:v2.configs.A.matched_lesions (x100 %)` |
| 20261206 | 5 | 1 | `evidence:training.summary_corrected.seed` |
