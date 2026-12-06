# OncoScope 3D: defense guide

**Group G-18 · Project Prj-02 · Computer Vision, Fall 2026 · FAST-NUCES Islamabad**
Talha Zaheer (23i-2609) · Abdullah Tariq (23i-2091) · Defense on Tuesday 8 December 2026

Part 1 answers the 26 questions the examiners are most likely to ask. Each answer is written to be said in under a minute and is followed by what to add if pressed and where to look in the code. Part 2 is the appendix the 14-slide deck leaves out: equations, the full result tables, the lost-lesion audit, the system diagram, more failure cases and the limitations.

How to use it:

- Every number here comes from the committed artifacts. The four tables in Appendix B to E are written by `make_guide_tables.py` from the evidence files, and every other number was checked by `04_Verification/check_report_numbers.py --docs` (result in `04_Verification/docs_number_audit.md`). If you need a number that is not here, say you would have to check it.
- "We did not measure that" is a good answer. A clear boundary is better than a confident guess.
- Before the defense, open each file the answers point to and read the function once. Line numbers refer to commit `d2bd26d`.

> This guide was drafted with an AI assistant (Claude Code) from the repository, the report and the artifacts, for the group's review. Check every answer against the code and your own understanding. If asked about AI use, point to the report's "Use of AI assistance" paragraph.

## The project in 30 seconds

We re-implemented AdaMM, a method for brain-tumour segmentation when MRI sequences are missing, from its paper, and trained it on a 4-core desktop CPU with 200 brain-metastasis patients. It works only partly: the complete-input class-mean Dice is 0.160, the necrotic core is never predicted because its presence gate stays closed, and the model predicts about 99 fragments per case against 6.3 real lesions. We then tested two training-free clean-up steps under protocols fixed in advance. Size filtering (v1) removed false positives but deleted real lesions, so it failed. Foreground masking alone (v2), run once on 26 untouched patients, gave a supported but small gain: Dice +0.0007, false-positive volume −0.75 mL per case, no lesion lost. Everything runs in a web workstation with 2D and 3D views. It is a research tool, not a clinical one.

## Part 1. The 26 viva questions

### Q1. What is our novelty?

**Say.** We did not invent a new network, and we say so. AdaMM and its three modules belong to Zhu et al. Our contribution is the work around it:

- an independent re-implementation from the paper's equations that trains on a desktop CPU;
- a balanced schedule over all 15 input combinations, and an evaluation on all of them;
- a diagnosis of why the model fails: fragmented false positives, and a presence gate that never opens for the necrotic core;
- a controlled, pre-registered test of spatial refinement. It gave one negative result (size filtering deletes real lesions) and one confirmed but small positive result (foreground masking);
- a working research workstation that shows the model, its results and its provenance.

**If pressed.** The novelty is in the method of testing, not in the architecture. The refinement hypotheses and their pass/fail rules were committed before the test patients were processed. We report the negative result as a result.

**Look at.** The report's Contributions paragraph and its table "What belongs to the original paper and what this work adds"; `configs/spatial_refinement_protocol.json`, `configs/spatial_refinement_protocol_v2.json`.

### Q2. What belongs to the original paper?

**Say.** These come from Zhu et al., AdaMM, Medical Image Analysis 2026 (`doi:10.1016/j.media.2026.104108`, `arXiv:2509.15017v2`):

- the teacher–student design;
- the adapter bank, with one adapter per input combination;
- GARM, the graph module;
- BBDM, the bottleneck distillation with its Gram-matrix (GSME) and adversarial terms;
- LGRM, the lesion-presence head and gate;
- the joint objective $\mathcal{L}_{joint}=\mathcal{L}_{mse}+\mathcal{L}_{BBDM}+\mathcal{L}_{LGRM}$.

The paper also reports results on our dataset. Its code is public but has no licence file, so we did not copy it. We wrote our own version from the equations.

**If pressed.** Where the paper does not specify a detail, we chose an interpretation and recorded it in `docs/research/adamm_traceability.md`:

- the teacher bottleneck is the GSME anchor;
- the discriminator is a three-layer 3D convolutional classifier;
- graph attention is single-head;
- there are 32 graph nodes;
- the weighted Dice term is read as $w_i(1-\text{Dice}_i)$.

**Look at.** `oncoscope/models/adamm/` (the docstrings cite the paper's equation numbers). In the report: "Literature Review" (AdaMM) and "Baseline Methodology" (Interpretations).

### Q3. What did we implement ourselves?

**Say.** All the code in this repository:

- the AdaMM modules, the training loops and the combination sampler;
- preprocessing, and sliding-window inference with the gate and mutually exclusive decoding;
- the metrics, including lesion matching and the bootstrap;
- the spatial refinement and the protocol runner;
- the FastAPI backend, with its SQLite store, jobs, slices, meshes and exports;
- the React workstation.

We also built the patient split, ran both trainings, and wrote and ran both protocols. We used AI coding assistants throughout (Claude Code, and OpenAI Codex for the frontend), as the report discloses. We directed the work, checked the results, and should be able to explain every part.

**If pressed.** A review of our own training code found two real bugs, both fixed before the final training run:

- The student had no ground-truth gradient on the logits that inference uses, so we added $\mathcal{L}_{seg}$.
- A single optimiser was training the discriminator to cooperate with being fooled, so we split training into two optimisers.

**Look at.** The code map in Appendix J. The docstrings of `joint_loss` (`oncoscope/models/adamm/model.py:108`) and `train_step` (`oncoscope/models/adamm/training.py:64`) describe both fixes.

### Q4. Why AdaMM?

**Say.** Our instructor approved it as the project's reference method on 5 December 2026, replacing our earlier choice. It also fits the assignment well. One framework covers three assigned items:

- missing modalities: one student handles all 15 combinations;
- feature distillation: BBDM transfers knowledge from teacher to student;
- false-positive reduction: LGRM's presence gate.

Its paper also reports results on Pretreat-MetsToBrain-Masks, a public brain-metastasis dataset we could download.

**If pressed.** Our literature review covers the alternatives. HeMIS fuses per-sequence embeddings by their mean and variance; RFNet, mmFormer, M3AE and ShaSpec are the others. AdaMM's appeal is one network with a small adapter per combination, instead of one model per combination.

**Look at.** `docs/research/00_registry.md` (primary reference); the report's "Literature Review".

### Q5. Why four MRI modalities?

**Say.** They are the standard brain-tumour MRI protocol and exactly what the dataset provides. Each shows different tissue:

- **T1** shows anatomy.
- **T1Gd** is T1 after gadolinium contrast; it shows enhancing tumour, where the blood–brain barrier is broken.
- **T2** shows fluid and oedema.
- **FLAIR** is T2 with the fluid signal suppressed, so the oedema around the tumour stands out.

Our results confirm this division of labour:

- Enhancing-tumour Dice is below 0.0001 in all seven combinations without T1Gd.
- Oedema Dice is at least 0.25 in every combination with FLAIR, at most 0.19 without it, and 0.030 with T1 alone.

**Look at.** Appendix B (all 15 combinations); `oncoscope/preprocessing/adamm_transforms.py:44` (channel order T1, T1Gd, T2, FLAIR; file suffixes `t1n`, `t1c`, `t2w`, `t2f`).

### Q6. Why 15 combinations?

**Say.** Each of the four sequences is either present or missing, which gives $2^4=16$ patterns. The pattern with nothing present is not an input, so 15 remain.

- The code turns the presence pattern into a combination index c from 1 to 15 by reading it as a 4-bit number: T1 = 1, T1Gd = 2, T2 = 4, FLAIR = 8.
- An input with nothing present is refused.
- The index selects one of 15 adapters.
- During training, a balanced sampler gave every combination the same share: each was used 146 or 147 times out of 2,192 updates.

**If pressed.** Missing sequences are filled with zeros, so the network always receives four channels. The index tells it which channels are real.

**Look at.** `oncoscope/models/adamm/backbone.py:27` (`modality_mask_to_combination_id`), `backbone.py:94` (`AdapterBank`), `oncoscope/models/adamm/combination_sampling.py:33` (`BalancedCombinationSampler`).

### Q7. How does teacher/student distillation work?

**Say.** Training has two stages.

1. **Teacher.** A plain 3D encoder–decoder is trained on complete inputs with BCE plus soft Dice: 11 epochs, 1.7 hours. It is then frozen.
2. **Student.** In every step, the teacher sees the complete patch. The student sees the same patch with the sequences of one combination zero-filled, plus that combination's index.

The student learns from four signals:

- it imitates the teacher's probability map ($\mathcal{L}_{mse}$);
- BBDM makes the correlations between its encoder, decoder and bottleneck features match the teacher's (GSME). It also tries to make its bottleneck indistinguishable from the teacher's to a discriminator (the adversarial term);
- LGRM trains a lesion-presence head;
- our added $\mathcal{L}_{seg}$ compares the student's own output with the ground truth.

At inference the teacher and the discriminator are dropped. Only the student, its adapters, GARM and the presence head remain.

**If pressed.** Each step makes two optimiser updates:

1. The student and the presence head minimise the total loss while the discriminator is frozen.
2. The discriminator alone is trained, on detached features, to tell teacher (real) from student (fake).

With one shared optimiser, as we had at first, the discriminator was trained to cooperate with being fooled instead of competing.

**Look at.** `oncoscope/models/adamm/teacher_training.py:46` (`teacher_train_step`), `oncoscope/models/adamm/training.py:64` (`train_step`), `oncoscope/models/adamm/model.py:108` (`joint_loss`).

### Q8. Explain GARM, BBDM and LGRM.

**GARM (graph-guided adaptive refinement).** The student's bottleneck exists in two versions: the generic feature from the encoder, and the adapted feature from the selected adapter. For each version, GARM:

1. soft-assigns the voxel features to 32 graph nodes, using learnable node means and scales (Appendix A);
2. enhances the two graphs with a graph convolution over their cross-affinity;
3. connects nodes whose cosine similarity is above 0.8;
4. refines the nodes with graph attention;
5. projects the result back onto the voxel grid.

In short, it reasons over regions instead of single voxels, and fuses what the adapter learned with what the encoder saw.

**BBDM (bi-bottleneck distillation).** It transfers knowledge from teacher to student at the feature level, with two terms (weighted λ = θ = 1):

- **GSME:** builds Gram-type correlation matrices between the encoder, decoder and bottleneck features of the teacher and of the student, and penalises their difference;
- **adversarial:** a discriminator compares the student's bottleneck with the teacher's.

**LGRM (lesion-presence-guided reliability).** A small head on the last decoder features predicts, for each class, the probability that the class is present in the volume.

- At inference, a class's segmentation is kept only if that probability is above 0.5.
- In training, each class's Dice term is weighted by how wrong the presence prediction was, $w_i=|\hat p_i-y_i|+1$, and a classification loss is added.

**If pressed.** LGRM is the module meant to suppress false positives, and in our training it did not learn to. Its NET probability never reaches 0.5, and its ED and ET probabilities never fall below 0.5 (Q12).

**Look at.**

- GARM: `oncoscope/models/adamm/graph_module.py:220` (`GARM`), `:122` (`build_cross_graph_adjacency`), `:93` (`_SimpleGAT`).
- BBDM: `oncoscope/models/adamm/bbdm.py:58` (`global_style_matching_loss`), `:111` (`BottleneckDiscriminator`), `:194` (`bbdm_loss`).
- LGRM: `oncoscope/models/adamm/lgrm.py:35` (`LesionPresenceHead`), `:66` (`gate_segmentation_by_presence`), `:90` (`presence_weights`), `:97` (`lgrm_loss`).

### Q9. Why CPU training?

**Say.** It was the hardware we had: one desktop with an Intel Core i5-3470 (4 cores, 3.2 GHz), 16 GB RAM and no GPU. We used no paid cloud compute.

We measured before deciding. One training step at the paper's input size took 53.1 s and 5.2 GB of memory, so the paper's schedule of 1,000 epochs would have taken about 84 days. We therefore trained on $64^3$ patches with batch size 1: 11 teacher epochs and 16 student epochs, about 5 hours in total.

**If pressed.** The consequence is an under-trained model. The report treats every result as that of a constrained adaptation, not as a test of AdaMM itself.

**Look at.** `artifacts/adamm_cpu/feasibility_probe.json`, `artifacts/adamm_cpu/real_data_benchmark.json`; the report's compute table in "Implementation Details".

### Q10. Why 64³ patches?

**Say.** Speed and memory. Time per training step, measured on real data:

| Input size | Time per step |
|---|---|
| $64^3$ | 3.1 s |
| $96^3$ | 8.6 s |
| $128^3$ | 21.9 s |
| 160 × 192 × 168 (the paper's input) | 53.1 s |

$64^3$ was the only size that allowed tens of epochs in hours.

- **Training:** patches are drawn half centred on tumour and half on background.
- **Inference:** the whole volume is covered by a sliding window of $64^3$ patches, with 25% overlap and Gaussian blending of the overlaps.

**If pressed.** The cost is context. A 64 mm cube sees only part of the brain, and half the training patches contain tumour, so the model rarely learns what normal brain far from any tumour looks like. That fits the false-positive fragments we see in full volumes.

**Look at.** `oncoscope/inference/adamm_predict.py:174` (`run_adamm_inference`, which builds `SlidingWindowInferer(roi_size=(64, 64, 64), overlap=0.25, mode="gaussian")`); `oncoscope/preprocessing/adamm_transforms.py:97` (`build_adamm_training_transforms`).

### Q11. Why is segmentation accuracy low?

**Say.** Mainly because of the training budget. We trained 11 and 16 epochs where the paper trains 1,000, and on $64^3$ patches instead of full volumes. Three effects follow:

- Most of the student's loss rewards agreement with the teacher, whose own class-mean Dice is only 0.201. A falling loss means better imitation of a weak teacher.
- Each of the 15 adapters received only about 7% of the updates.
- The presence gate never opens for the necrotic core, so one of the three classes always scores 0, which pulls the class mean down.

The student's complete-input class-mean Dice is 0.160; averaged over all 15 combinations it is 0.100.

**If pressed.** We also score more strictly than BraTS-style papers: three disjoint classes instead of nested regions, argmax decoding, and lesion-level detection alongside voxel Dice. Our numbers are therefore not comparable with the paper's.

**Look at.** The report's "Failure Analysis" section and its table comparing our setting with the paper's; Appendix B; `artifacts/adamm_cpu/student_val_results.csv`.

### Q12. Why did NET fail?

**Say.** Because the presence gate deletes it. We looked at the 94 cached inference cases (47 patients, two conditions each):

| Class | Presence probability (all 94 cases) | Gate at 0.5 |
|---|---|---|
| NET | 0.372 to 0.440 | always closed: channel zeroed |
| ED | 0.522 to 0.565 | always open |
| ET | 0.572 to 0.615 | always open |

The head gives almost the same values for every patient, so it acts as a fixed switch rather than a detector.

- The decoder itself does produce NET: on ungated validation crops, its NET Dice reached 0.197 at the best epoch.
- NET is also rare and small: only 4 of the 8 evaluation patients have any (46 to 9,857 mm³).

**If pressed.** Lowering the threshold or retraining the head after seeing these results would be tuning on data we had already evaluated, so we did not do it. The fix is longer training, followed by recalibrating the gate on new data.

**Look at.** `oncoscope/models/adamm/lgrm.py:66` (`gate_segmentation_by_presence`, threshold 0.5); `oncoscope/inference/adamm_predict.py:174`; `submission_final/04_Verification/evidence/derive_values.py` (`gate_presence`); deck slide 7.

### Q13. What causes false positives?

**Say.** Many small, mostly oedema-like fragments spread through the brain. On the 52 cases of protocol v2, the unrefined model:

- predicts 99.1 connected components per case against 6.3 annotated lesions, and 97.2 of those components match no lesion;
- has 33.8 mL of false-positive volume per case against 20.7 mL of missed tumour;
- so reaches a voxel precision of 0.399 and a sensitivity of 0.508.

Likely causes:

- patch training rarely shows normal brain far from tumour;
- the training schedule is short;
- the soft-Dice and BCE loss barely penalises many tiny components;
- the presence gate never closes the ED and ET channels.

**If pressed.** These false positives are inside the brain. Removing everything outside the brain's foreground removes only 2.2% of the false-positive volume (Q18).

**Look at.** `oncoscope/evaluation/metrics.py:57` (`per_region_lesion_metrics`), `:184` (`lesion_matching_metrics`); `artifacts/spatial_refinement/confirmatory_v2/summary.json`; the report's "False positives and fragmentation".

### Q14. Why did v1 fail?

**Say.** By its own pre-registered rule.

- **Selection.** On validation data, protocol v1 chose a filter, C*, that removes core components under 50 mm³ and oedema-only components under 250 mm³. C* was frozen before the test patients were processed.
- **Gains on the 13 test patients (26 cases).** Class-mean Dice improved by 0.0020 (95% CI 0.0010 to 0.0031). False-positive volume fell by 1.95 mL per case. Predicted components fell from 111 to 28 per case.
- **Cost.** Matched lesions fell from 56 to 45 of 178.
- **Verdict.** The rule required that no lesion be lost, so the verdict is "not supported".

**Why lesions were lost.** The audit found 10 real lesions in 5 cases, each 128 to 1,624 mm³, that the model had detected only through one small oedema-only fragment of 2 to 201 mm³. When the model under-segments a real metastasis, often with the wrong class, what is left looks exactly like a false positive. Size alone cannot tell the two apart. The eleventh lost match comes from one-to-one re-matching.

**Look at.** Appendix C and D; `artifacts/spatial_refinement/lost_lesions.json`; `oncoscope/postprocessing/spatial_refinement.py:105` (`refine_segmentation`); commit `bef000a`.

### Q15. Why was v2 scientifically necessary?

**Say.** Because the good news in v1 was found after looking at the test data.

- In v1, arm B (foreground masking alone) met every criterion on the test patients: Dice +0.0008, false-positive volume −0.67 mL, no lesion lost.
- But B was only the comparison arm, not the pre-registered choice. Claiming it after seeing the test results would mean picking the winner on the test data.
- Protocol v2 therefore tested B alone, with nothing to tune, on the 26 test patients v1 had never touched. The protocol was written and committed before the run.
- The protocol and the analysis code were committed and pushed at 09:49:31 UTC (commit `698efbe`), and inference started at 09:49:55 UTC.

**If pressed.** The runner enforces all this. It refuses to start unless the protocol and the analysis code are committed unchanged and on origin/main. It checks that the patient list equals the test split minus v1's patients, verifies the checkpoint hashes, and refuses to run again once a result exists.

**Look at.** `scripts/run_spatial_refinement_evaluation.py:783` (`run_confirm`; the run-once check follows it), `:708` (`verify_preregistration`), `:690` (`check_v2_patients`); `configs/spatial_refinement_protocol_v2.json`.

### Q16. What did the confidence intervals establish?

**Say.** That the v2 improvement is very unlikely to be resampling noise, for this model and this kind of patient. We used a 95% percentile bootstrap over patients:

1. Draw 26 patients with replacement. Keep both conditions of each drawn patient together, because they come from the same person.
2. Recompute the mean B − A difference.
3. Repeat 10,000 times, then take the 2.5th and 97.5th percentiles.

| Metric | B − A | 95% CI |
|---|---|---|
| Dice | +0.0007 | 0.0004 to 0.0010 |
| False-positive volume | −0.75 mL per case | −1.08 to −0.51 mL |

Both intervals exclude zero.

**What they do not establish.**

- clinical relevance;
- behaviour on other datasets;
- variation between training runs, since there is only one trained model.

They measure only the uncertainty that comes from which patients were sampled. For comparison, v1 used a bootstrap over cases with 1,000 resamples.

**Look at.** `scripts/run_spatial_refinement_evaluation.py:539` (`patient_cluster_bootstrap`); `oncoscope/evaluation/metrics.py:159` (`paired_bootstrap_ci`); Appendix E.

### Q17. How much did we improve?

**Say.** By a small amount, and we state it exactly. In protocol v2, foreground masking:

- raised class-mean Dice by 0.0007 on a 0 to 1 scale: 0.07 percentage points, or 0.4% of the baseline's 0.1640 (it is not 7%);
- lowered false-positive volume by 0.75 mL per case, 2.2% of the baseline's 33.8 mL;
- left missed volume and sensitivity unchanged in every case, and kept all 100 lesion matches;
- raised Dice in 40 of 52 cases and lowered it in none.

The gain is larger with complete input (+0.0012) than with T1Gd missing (+0.0002).

**Look at.** Appendix E; deck slide 11; `artifacts/spatial_refinement/confirmatory_v2/summary.json`.

### Q18. Why is the improvement small?

**Say.** Because masking can only remove predictions outside the brain, and most errors are inside it. After masking, 97.8% of the false-positive volume remains, as oedema-like fragments within the brain. A step that only deletes voxels outside the foreground cannot reach them. Suppressing them is the model's job, specifically LGRM's, and in our training it did not learn it. The remedy is better training, not more post-processing.

**Look at.** The report's "Discussion" ("Why the gain is small"); `submission_final/04_Verification/evidence/derived_values.json` (`v2.fp_share_inside_foreground_pct`).

### Q19. Why is lesion preservation important?

**Say.** Brain metastases are often multiple and small, so each lesion counts. A missed small metastasis matters more than a few extra voxels on a large one, and voxel Dice hides that difference.

Our v1 failure case shows it: in patient 00124 (complete input), C* raised whole-tumour Dice from 0.736 to 0.745 while matched lesions fell from 7 to 5. Both protocols therefore made "no lesion lost" a hard condition, fixed before the data were seen.

**If pressed.** Keeping 100 of 100 matched lesions in v2 means masking deleted none of the lesions the baseline had found. It does not mean every lesion is found: the baseline finds 100 of 326 (31% pooled).

**Look at.** `oncoscope/evaluation/metrics.py:184` (`lesion_matching_metrics`), `:219` (`lesion_level_precision_recall`); report Figure 7.

### Q20. Why is foreground masking not a new invention?

**Say.** Restricting predictions to the brain is standard practice.

- Skull stripping, for example with HD-BET, is a routine preprocessing step.
- Removing small or disconnected components is part of DeepMedic and nnU-Net.

We claim neither technique. What we did:

- adapted the foreground to missing inputs: it is the union of the non-zero voxels of whichever sequences are present, with interior holes filled;
- tested it under a pre-registered protocol on untouched patients.

**If pressed.** The foreground is meaningful only because the dataset is already skull-stripped, so the background is exactly zero. A raw scan would need brain extraction first.

**Look at.** `oncoscope/postprocessing/spatial_refinement.py:80` (`anatomical_foreground`), `:46` (`RefinementConfig`); the report's "Proposed Spatial Refinement".

### Q21. What does the database store?

**Say.** Metadata and pointers, not images. SQLite, accessed through SQLAlchemy, holds seven tables:

| Table | What it holds |
|---|---|
| studies | one row per study |
| study files | sequence name, relative path, SHA-256 |
| inference jobs | mode; status (queued, running, completed, failed, cancelled); progress; error |
| inference results | mask path, latency, peak memory, device, missing sequences, per-class voxel counts, the affine; for a refined mask, its path and provenance |
| lesions | each connected component's volume, centroid and bounding box |
| experiments | registered research results |
| activity events | a log of actions |

The volumes, masks and 3D meshes themselves are files under the storage root.

**If pressed.**

- The default database is `data/app_storage/oncoscope.db`.
- `ONCOSCOPE_DB_PATH` and `ONCOSCOPE_STORAGE_ROOT` point it elsewhere. That is how the portable demo gets its own empty database (`demo_data\oncoscope_demo.db`).
- Deleting a study removes its files, jobs and results through the ORM cascade, and, since commit `d2bd26d`, its cached meshes too.

**Look at.** `oncoscope/storage/db.py:56` to `:168` (one class per table), `:30` (`db_path`), `:37` (`storage_root`).

### Q22. How does 3D mesh generation work?

**Say.**

1. For the requested class, the backend takes the binary mask from the stored label map.
2. It runs marching cubes (scikit-image) at level 0.5 with the voxel spacing, which turns the boundary of the voxels into a triangle surface.
3. The surface is written as a binary glTF (GLB) file, cached on disk once per job, class and variant.
4. The browser renders it with three.js.

A class with no predicted voxels has no surface, so no mesh is produced for it.

**Look at.** `oncoscope/visualization/mesh.py:28` (`extract_mesh`), `:35` (`write_glb`); `oncoscope/api/main.py:1305` (`GET /api/v1/jobs/{job_id}/mesh/{region}`); `frontend/src/mesh.tsx`.

### Q23. What is deployed online?

**Say.** Only the frontend runs in the cloud.

1. `https://cv-proj-flame.vercel.app/` serves the static React build from Vercel.
2. Every API call goes over HTTPS through a Cloudflare tunnel to the FastAPI backend on our own computer.
3. That computer runs the CPU model and keeps the SQLite database and the files.

It is a research demo reachable from outside, not a hosted service, and we promise no uptime.

**Know the details.** We checked the deployed bundle on 6 December 2026:

- The Vercel build sends no API key. It is the anonymous frontend of commit `00cff8b`.
- The backend requires an `X-API-Key` header only when `ONCOSCOPE_API_KEY` is set. The public site therefore works only against a backend started without a key, and that backend should use its own research-demo database.
- The tunnel address is a temporary `trycloudflare.com` hostname, built into the bundle through `VITE_API_BASE`. If the tunnel restarts with a new hostname, the Vercel variable must be updated and the site rebuilt.

**If pressed about the second computer.** The group reports a successful inference from another PC through this chain. No log or screenshot of that run is stored, so we do not present it as verified.

**Look at.** `oncoscope/api/main.py:163` to `:176` (the API-key middleware); `docs/handoff/ANONYMOUS_RESEARCH_DEMO.md`; `docs/handoff/CLAUDE_VERCEL_CORS.md`; deck slide 12.

### Q24. What happens if the backend PC shuts down?

**Say.** The Vercel page still loads, because it is static, but nothing that needs the API works: no study list, no upload, no inference, no results.

- A running job is lost. When the backend starts again it marks such a job "failed", with the reason "interrupted: server restarted while this job was running". Queued jobs are also marked failed instead of hanging forever.
- Data already saved in SQLite and on disk survives.
- If the tunnel comes back with a new hostname, the frontend must be pointed at it and redeployed.

**For the defense.** We do not depend on it. The portable offline build runs the same code on one laptop at `http://127.0.0.1:8765`, with its own demo database and no internet.

**Look at.** `oncoscope/api/main.py:70` (`_recover_interrupted_jobs`), `:911` (`_run_job`); `docs/deployment/PORTABLE_DEMO.md`.

### Q25. Why is this not clinically validated?

**Say.** It has not been tested the way a clinical tool must be, and its accuracy is far too low anyway.

**What was not done:**

- It was trained and evaluated on one public dataset, with our own split.
- The baseline evaluation uses 8 validation patients and the refinement tests use 39 test patients.
- There is no external dataset, no comparison with radiologists, no prospective study and no regulatory process.

**What it cannot do:**

- It never outputs the necrotic core.
- It misses most lesions (100 of 326 matched).
- It expects skull-stripped, co-registered NIfTI input.

The application itself says it is a research environment, not for clinical diagnosis.

**Look at.** The limitations in Appendix H; `frontend/src/pages.tsx` (the "Not for clinical diagnosis" notice).

### Q26. What remains outside the project scope?

**Say.** Two assigned items were not done:

- **Whole-body PET/CT:** we had no data or checkpoint for it. The API's whole-body endpoint answers 503 "unavailable".
- **Artifact robustness:** we ran no noise, bias-field or resolution study.

Also outside what we did:

- training at the paper's schedule on a GPU;
- external validation;
- recalibrating the presence gate;
- false-positive filters based on probability or intensity rather than size;
- offering B in the application's "refined" option, which still applies v1's C*;
- brain extraction for raw scans.

**Look at.** `oncoscope/api/main.py:1673` (`submit_whole_body_job`); `oncoscope/inference/whole_body_adapter.py`; `configs/spatial_refinement_selected.json` (C*, still used by the app); the report's "Conclusion and Future Work".

### Other questions worth preparing

- **Are the 15-combination numbers held out?** No. They use the first 8 validation patients, and 6 of those also chose between the best and the last student checkpoint (class-mean Dice 0.181 against 0.155). The held-out numbers are the test results of v1 (13 patients) and v2 (26).
- **Why is your student bigger than the paper's (14.1 M against 7.10 M parameters)?** 13.3 M of our 14.1 M are the 15 adapters, 0.89 M each. Our adapter design is our reading of the paper. With our narrow backbone (16 base channels) the adapters dominate the count. Only one adapter runs per input, so a forward pass uses about 1.75 M. The teacher has 0.73 M.
- **Why did you add $\mathcal{L}_{seg}$?** Neither $\mathcal{L}_{mse}$ nor $\mathcal{L}_{LGRM}$ gives the decoder logits that inference uses a gradient from the ground truth. $\mathcal{L}_{mse}$ only imitates the teacher, and $\mathcal{L}_{LGRM}$ trains a different head. $\mathcal{L}_{seg}$ is a deviation from the paper, disclosed as such, not a contribution (`model.py:108`).
- **Why T1Gd missing as the second test condition?** In the 15-combination evaluation it was the missing sequence that hurt enhancing tumour most: ET collapses without it. Both protocols fixed this choice before testing.
- **Why did HD95 rise in some v2 cases?** HD95 is a 95th-percentile surface distance. Deleting voxels changes which surface points exist, so the percentile can rise in single cases even when nothing true is removed. Appendix E gives the count.
- **What does "undefined" Dice mean?** When the ground truth and the prediction of a class are both empty, Dice is 0/0. We exclude such values from means instead of scoring them 0 or 1, and report how many are defined (NET in 4 of 8 patients) (`metrics.py:13`).
- **Why mutually exclusive classes?** The dataset gives each voxel exactly one label (NET 1, ED 2, ET 3). We take the argmax over the three channels and keep a voxel only where the winning probability is at least 0.5 (`adamm_predict.py:144`, `_decode_mutually_exclusive_masks`).
- **What do the tests cover?** In the last full run before commit `d2bd26d`, 352 tests passed and 13 were skipped. They check shapes, gradient flow, metric edge cases, the refinement and the API on synthetic data. They cannot prove numerical agreement with the authors' code.
- **Why not tune the gate threshold or the filter after v1?** Any choice made after seeing test results is fitted to them. A new rule would need a new protocol and new untouched patients, and none are left.

## Part 2. Appendix

### A. Equations

GARM soft assignment of voxel feature $f_i$ to node $k$ (paper Eq. 6), with 32 nodes. Nodes whose cosine similarity exceeds $\tau=0.8$ are connected:

$$P_{k,i}=\frac{\exp\left(-\tfrac12\lVert(f_i-\mu_k)\odot\sigma_k^{-1}\rVert_2^2\right)}{\sum_{j=1}^{K}\exp\left(-\tfrac12\lVert(f_i-\mu_j)\odot\sigma_j^{-1}\rVert_2^2\right)}$$

BBDM. $\mathbf G_{enc}$, $\mathbf G_{dec}$ are the student's (or teacher's) encoder and decoder features and $\mathbf G_t$ is the teacher bottleneck. The matrices are built for the full-input (f) and missing-input (m) branches:

$$\mathbf M_1=\mathbf G_{enc}\mathbf G_{dec}^{\top},\quad \mathbf M_2=\mathbf G_{enc}\mathbf G_t^{\top},\quad \mathbf M_3=\mathbf G_{dec}\mathbf G_t^{\top}$$

$$\mathcal L_{GSME}=\frac{1}{4n^2}\sum_{i,j}\left(M^{f}_{i,j}-M^{m}_{i,j}\right)^2,\qquad \mathcal L_{BBDM}=\lambda\,\mathcal L_{adv}+\theta\,\mathcal L_{GSME},\quad \lambda=\theta=1$$

The paper writes the adversarial term as one expression:

$$\mathcal L_{adv}=\log\left(1-D(f^{f}_{GARM})\right)+\log D(f^{m}_{GARM})$$

We train it as a two-player game with two optimisers:

- the discriminator minimises $-\left[\log D(f^{f})+\log\left(1-D(f^{m})\right)\right]$;
- the student minimises $-\log D(f^{m})$.

See `bbdm.py:161` and `:175`.

LGRM presence, gate and Dice weight:

$$\hat{\mathbf p}=\sigma\left(\mathrm{GAP}(\mathbf q)\right),\quad \mathbf q=\mathrm{Conv}_{1^3}\left(\phi\left(\mathrm{BN}\left(\mathrm{Conv}_{3^3}(\mathbf u_2)\right)\right)\right),\qquad S^{*}_i=\mathbb 1\left[\hat p_i>0.5\right]S_i,\qquad w_i=\left|\hat p_i-y^{cls}_i\right|+1$$

Training objective. The paper's joint loss plus our segmentation term:

$$\mathcal L=\underbrace{\mathcal L_{mse}+\mathcal L_{BBDM}+\mathcal L_{LGRM}}_{\mathcal L_{joint}\ \text{(paper)}}+\underbrace{\mathcal L_{BCE}+\mathcal L_{Dice}}_{\mathcal L_{seg}\ \text{(ours)}}$$

Anatomical foreground for the available sequences $\mathcal S$:

- Arm B keeps $P\cap F$.
- Arm C then removes 26-connected core components smaller than $t_{core}$ and oedema-only components smaller than $t_{ed}$.

$$F=\mathrm{fill}\Big(\bigcup_{s\in\mathcal S}\{v: I_s(v)\neq 0\}\Big)$$

Metrics, for prediction $P$ and ground truth $G$:

$$\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|},\qquad \mathrm{Precision}=\frac{TP}{TP+FP},\qquad \mathrm{Sensitivity}=\frac{TP}{TP+FN}$$

$$\mathrm{HD95}=\max\left(P_{95}\,d(\partial P\to\partial G),\ P_{95}\,d(\partial G\to\partial P)\right)$$

- Volumes are in mm³ at 1 mm isotropic spacing.
- A lesion is a 6-connected component of the ground-truth whole tumour.
- A lesion counts as matched when it shares at least one voxel with a predicted component, under one-to-one matching.

### B. All 15 input combinations

<!-- BEGIN:combos -->
| c | T1 | T1Gd | T2 | FLAIR | NET | ED | ET | Class mean | Time (s) |
|---:|:-:|:-:|:-:|:-:|---:|---:|---:|---:|---:|
| 15 | ● | ● | ● | ● | 0.000 | 0.269 | 0.212 | **0.160** | 30.3 |
| 7 | ● | ● | ● | ○ | 0.000 | 0.189 | 0.188 | **0.126** | 30.1 |
| 11 | ● | ● | ○ | ● | 0.000 | 0.251 | 0.220 | **0.157** | 28.6 |
| 13 | ● | ○ | ● | ● | 0.000 | 0.261 | 0.000 | **0.087** | 29.7 |
| 14 | ○ | ● | ● | ● | 0.000 | 0.283 | 0.207 | **0.164** | 30.0 |
| 3 | ● | ● | ○ | ○ | 0.000 | 0.105 | 0.118 | **0.074** | 28.1 |
| 5 | ● | ○ | ● | ○ | 0.000 | 0.182 | 0.000 | **0.061** | 30.1 |
| 9 | ● | ○ | ○ | ● | 0.000 | 0.291 | 0.000 | **0.097** | 30.3 |
| 6 | ○ | ● | ● | ○ | 0.000 | 0.174 | 0.149 | **0.108** | 29.9 |
| 10 | ○ | ● | ○ | ● | 0.000 | 0.263 | 0.215 | **0.159** | 29.0 |
| 12 | ○ | ○ | ● | ● | 0.000 | 0.265 | 0.000 | **0.088** | 30.9 |
| 1 | ● | ○ | ○ | ○ | 0.000 | 0.030 | 0.000 | **0.010** | 27.5 |
| 2 | ○ | ● | ○ | ○ | 0.000 | 0.070 | 0.117 | **0.062** | 27.7 |
| 4 | ○ | ○ | ● | ○ | 0.000 | 0.163 | 0.000 | **0.054** | 29.5 |
| 8 | ○ | ○ | ○ | ● | 0.000 | 0.265 | 0.000 | **0.088** | 29.3 |
| Teacher | ● | ● | ● | ● | 0.0076 | 0.364 | 0.232 | **0.201** | 24.3 |

Student, eight validation patients, each combination evaluated on all of them; teacher with complete input only. NET is defined for 4 of the 8 patients and is 0.000 in every student row; it is included in the class mean. Mean of the 15 student class means: **0.100**. c is the adapter index: T1 = 1, T1Gd = 2, T2 = 4, FLAIR = 8, summed over the sequences present.
<!-- END:combos -->

### C. Protocol v1 (validation-selected filter, 13 test patients)

<!-- BEGIN:v1 -->
| Test arm (13 patients, 26 cases) | Class-mean Dice | WT FP (mL) | WT HD95 (mm) | Components / case | Matched lesions |
|---|---:|---:|---:|---:|---:|
| A: AdaMM output | 0.1284 | 26.92 | 72.5 | 111.1 | 56 of 178 |
| B: foreground mask | 0.1292 | 26.25 | 68.7 | 97.5 | 56 of 178 |
| C*: B + size filter (selected) | 0.1305 | 24.98 | 65.8 | 27.6 | 45 of 178 |

| Paired difference (case bootstrap, 1,000 resamples) | Class-mean Dice [95% CI] | WT FP mL [95% CI] | Matched lesions |
|---|---|---|---|
| C* − A (pre-registered) | +0.0020 [0.0010, 0.0031] | −1.95 [−2.39, −1.60] | 56 → 45 |
| B − A (exploratory) | +0.0008 [0.0003, 0.0014] | −0.67 [−1.01, −0.37] | 56 → 56 |
<!-- END:v1 -->

### D. Protocol v1 lost-lesion audit

<!-- BEGIN:lost -->
| Case | Matched lesions, A → C* | Lost lesion: volume (mm³) and annotated classes | What had detected it (removed by C*) |
|---|---|---|---|
| 00139, complete | 3 → 2 | 128 (ET 128) | oedema-only fragment of 4 mm³ (below 250) |
| 00124, complete | 7 → 5 | 773 (ED 352, ET 421) | oedema-only fragment of 31 mm³ (below 250) |
|  |  | 1624 (ED 1076, ET 548) | oedema-only fragment of 8 mm³ (below 250) |
| 00206, missing T1Gd | 3 → 1 | 639 (ED 104, ET 535) | oedema-only fragment of 155 mm³ (below 250) |
| 00096, missing T1Gd | 1 → 0 | 401 (NET 45, ED 114, ET 242) | oedema-only fragment of 65 mm³ (below 250) |
| 00124, missing T1Gd | 10 → 5 | 436 (ED 436) | oedema-only fragment of 34 mm³ (below 250) |
|  |  | 773 (ED 352, ET 421) | oedema-only fragment of 201 mm³ (below 250) |
|  |  | 1002 (ED 557, ET 445) | oedema-only fragment of 2 mm³ (below 250); oedema-only fragment of 17 mm³ (below 250) |
|  |  | 570 (ED 253, ET 317) | oedema-only fragment of 19 mm³ (below 250) |
|  |  | 1624 (ED 1076, ET 548) | oedema-only fragment of 15 mm³ (below 250) |

10 lesions in 5 cases lost their only overlapping prediction; the matched count fell by 11 in these cases, the extra one through one-to-one re-matching. Every covering fragment was oedema-only and inside the brain foreground, so foreground masking (B) kept all of them.
<!-- END:lost -->

### E. Protocol v2 (foreground masking, 26 untouched test patients)

<!-- BEGIN:v2 -->
| Metric (mean of 52 cases) | A | B | B − A | 95% CI (patient bootstrap) | Cases B > A / B < A |
|---|---:|---:|---:|---|---|
| Class-mean Dice | 0.1640 | 0.1647 | +0.0007 | [0.0004, 0.0010] | 40 / 0 |
| WT Dice | 0.4160 | 0.4186 | +0.0025 | [0.0013, 0.0040] | 43 / 0 |
| WT FP volume (mL) | 33.840 | 33.092 | −0.749 | [−1.076, −0.508] | 0 / 50 |
| WT FN volume (mL) | 20.658 | 20.658 | +0.000 | [0.000, 0.000] | 0 / 0 |
| WT HD95 (mm) | 73.16 | 71.79 | −1.37 | [−2.74, −0.45] | 19 / 26 |
| WT precision | 0.3992 | 0.4025 | +0.0033 | [0.0021, 0.0049] | 43 / 0 |
| WT sensitivity | 0.5083 | 0.5083 | +0.0000 | [0.0000, 0.0000] | 0 / 0 |
| Predicted components / case | 99.1 | 80.5 | −18.6 | [−24.8, −13.2] | 0 / 50 |
| Matched lesions (of 326) | 100 | 100 | 0 | no case lost a lesion | |
| Class-mean Dice, complete input | 0.1945 | 0.1957 | +0.0012 | [0.0008, 0.0017] | |
| Class-mean Dice, T1Gd missing | 0.1334 | 0.1336 | +0.0002 | [0.0000, 0.0006] | |
<!-- END:v2 -->

### F. System: backend, database and deployment

```
PUBLIC DEMO (works only while the group's PC and the tunnel are up)

  Browser ──HTTPS──> Vercel: static React build of frontend/ (VITE_API_BASE = tunnel URL)
     │
     └──HTTPS API──> Cloudflare quick tunnel (*.trycloudflare.com), cloudflared on the group's PC
                        │
                        v
                     FastAPI + uvicorn            oncoscope/api/main.py
                       ├─ API key, CORS, size and rate limits   (main.py:163, api/limits.py)
                       ├─ upload + validation                    (main.py:749, :806)
                       ├─ job thread, waits for a free slot      (main.py:911, limits.py:198)
                       │     └─> AdaMM student on the CPU       (inference/adamm_predict.py:174)
                       ├─ SQLite: studies, files, jobs, results, lesions, experiments, events
                       │                                         (storage/db.py)
                       └─ files under storage_root(): NIfTI uploads, masks, GLB meshes

DEFENSE DEMO (portable, offline)

  Browser ──> http://127.0.0.1:8765  FastAPI serves frontend/dist and the API from one process
                                     same backend code, own database demo_data\oncoscope_demo.db
```

The request flow of one analysis:

| Step | Endpoint | What happens |
|---|---|---|
| Create study | `POST /api/v1/studies` | study row, pipeline `adamm` |
| Upload | `POST /api/v1/studies/{id}/upload` | one file per sequence; size, type and path checks (`storage/files.py`) |
| Validate | `POST /api/v1/studies/{id}/validate` | at least one sequence; all volumes must load and share shape, affine and finite values |
| Run | `POST /api/v1/studies/{id}/jobs` | job `queued`; a thread waits for an inference slot (`ONCOSCOPE_MAX_CONCURRENT_INFERENCE`), runs AdaMM, and writes the mask, result and lesion rows |
| Poll and view | `GET /api/v1/jobs/{id}`, `/result`, `/slices/{plane}/{index}`, `/measurements`, `/mesh/{region}` | status, slices, volumes, 3D surface |
| Export | `GET /api/v1/jobs/{id}/export/nifti`, `/export/json` | mask NIfTI, JSON summary |
| Refine (optional) | `POST /api/v1/jobs/{id}/refinement` | second mask next to the original; today with v1's C* (`configs/spatial_refinement_selected.json`) |
| Provenance | `GET /api/v1/research/model-provenance`, `/research/robustness-results` | checkpoint hash, registered results |

### G. More failure cases

| Case | What it shows | Where |
|---|---|---|
| 00164, validation, complete input | Largest whole-tumour false-positive volume: 57.9 mL; WT Dice 0.369 | report Figure 6, deck slide 7 |
| 00140, validation, complete input | Largest NET volume, 9,857 mm³, none of it predicted | report Figure 6, deck slides 1 and 4 |
| 00124, v1 test, complete input | C* removed 10 true-positive voxels; matched lesions 7 → 5 while WT Dice rose from 0.736 to 0.745 | report Figure 7, deck slide 9 |
| 00106, v2 test, complete input | Largest false-positive reduction: B removed 3,162 voxels, none true positive; false-positive volume 10.13 → 6.97 mL | report Figure 8, deck slide 8 |
| 00090, validation, the demo case | 28,335 mm³ of oedema predicted with Dice 0: all of it false positive, and the 142 mm³ of real oedema missed | deck slide 12, app screenshots |
| Any combination without T1Gd | Enhancing tumour collapses: Dice below 0.0001 in all seven | Appendix B |
| T1 only | Oedema Dice 0.030 | Appendix B |
| HD95 in v2 | Rises in single cases although B removes no true positive | Appendix E |

### H. The 15 limitations

| Limitation | Evidence | Consequence |
|---|---|---|
| Low baseline segmentation accuracy | Class-mean Dice 0.160 (validation, complete input); 0.164 (v2 test, A, both conditions) | Not usable for clinical decisions |
| Failed NET predictions | Presence gate closed in 94 of 94 cases | No necrotic-core output; class means include a zero |
| Teacher outperforming student under complete inputs | 0.201 against 0.160 | Distillation not converged in 16 epochs |
| Limited CPU training | 11 + 16 epochs on $64^3$ patches, 5.0 h in total | Far from the paper's schedule of 1,000 epochs |
| Different protocol from the published AdaMM study | Hardware, input size, schedule, split, classes and objective all differ | No numerical comparison with the paper |
| Small absolute magnitude of the supported v2 improvement | Dice +0.0007 (0.07 percentage points); false-positive volume −2.2% | A clean-up step, not a fix |
| Most false-positive volume remaining inside the brain | 97.8% of it lies inside the foreground | Needs suppression by the model |
| Overall lesion detection remaining limited | 100 of 326 lesions matched (v2) | Many metastases are missed |
| Size-based filtering deleting true detections | v1: 56 → 45 matched lesions | Size rules rejected for this model |
| Dependence on skull-stripped MRI input | Foreground = non-zero voxels | Raw scans need brain extraction first |
| Lack of external-dataset and clinical validation | One dataset, our own split | Generalisation unknown |
| Original whole-body PET/CT scope not implemented | Endpoint returns 503; no data or checkpoint | Open item of the assignment |
| Artifact robustness not fully addressed | No noise, bias-field or resolution study | Open item of the assignment |
| Research-only status | No regulatory or clinical evaluation | Not a medical device |
| Deployment availability depending on the host and tunnel | Self-hosted backend behind a quick tunnel | No uptime; the portable build is the fallback |

### I. Numbers to know

- **Data:** 200 patients; 2,002 automated checks, none failed; split 137 / 24 / 39 (seeds 42 and 43); the 39 test patients divide into 13 (v1) and 26 (v2).
- **Training:** teacher 11 epochs, 1.7 h; student 16 epochs, 3.3 h; best in-training validation Dice 0.188 at epoch 14 (centre crops, no gate).
- **Model:** student 14.1 M parameters (13.3 M in adapters, about 1.75 M active per input); teacher 0.73 M.
- **Compute:** a step at the paper's size takes 53.1 s, so 1,000 epochs would take about 84 days. Inference takes 27.5 to 30.9 s per volume for the student and 24.3 s for the teacher. Refinement takes 1.3 s (B) to 2.1 s (C*).
- **Baseline:** class-mean Dice, complete input: student 0.160, teacher 0.201; mean over 15 combinations 0.100. NET gate probability 0.372 to 0.440 in all 94 cases.
- **False positives (v2, A):** 99.1 components against 6.3 lesions per case; 33.8 mL false-positive against 20.7 mL missed; precision 0.399, sensitivity 0.508.
- **v1 (C*):** Dice +0.0020 [0.0010, 0.0031]; false-positive volume −1.95 mL; matched lesions 56 → 45 of 178; not supported.
- **v2 (B):** Dice +0.0007 [0.0004, 0.0010]; false-positive volume −0.75 mL [−1.08, −0.51]; 100 of 326 lesions kept; supported, small.
- **Pre-registration:** commit `698efbe` at 09:49:31 UTC; run started at 09:49:55 UTC; v1's selection was frozen at 08:19:58 UTC, all on 6 December 2026.

### J. Code map

| Topic | File | Read first |
|---|---|---|
| Student, teacher, joint loss | `oncoscope/models/adamm/model.py` | `AdaMMStudent` :66, `joint_loss` :108 |
| Adapters, combination index | `oncoscope/models/adamm/backbone.py` | `modality_mask_to_combination_id` :27, `AdapterBank` :94 |
| GARM | `oncoscope/models/adamm/graph_module.py` | `GARM` :220, `build_cross_graph_adjacency` :122 |
| BBDM | `oncoscope/models/adamm/bbdm.py` | `global_style_matching_loss` :58, `bbdm_loss` :194 |
| LGRM | `oncoscope/models/adamm/lgrm.py` | `LesionPresenceHead` :35, `gate_segmentation_by_presence` :66 |
| Balanced combinations | `oncoscope/models/adamm/combination_sampling.py` | `BalancedCombinationSampler` :33 |
| Training | `oncoscope/models/adamm/training.py`, `teacher_training.py` | `train_step` :64, `_validate` :126, `teacher_train_step` :46 |
| Preprocessing | `oncoscope/preprocessing/adamm_transforms.py` | `build_adamm_training_transforms` :97 |
| Inference | `oncoscope/inference/adamm_predict.py` | `run_adamm_inference` :174, `_decode_mutually_exclusive_masks` :144 |
| Refinement | `oncoscope/postprocessing/spatial_refinement.py` | `anatomical_foreground` :80, `refine_segmentation` :105 |
| Metrics | `oncoscope/evaluation/metrics.py` | `dice_per_channel` :13, `lesion_matching_metrics` :184, `paired_bootstrap_ci` :159 |
| Protocols | `scripts/run_spatial_refinement_evaluation.py` | `run_confirm` :783, `patient_cluster_bootstrap` :539 |
| Meshes | `oncoscope/visualization/mesh.py` | `extract_mesh` :28, `write_glb` :35 |
| API | `oncoscope/api/main.py` | API key :163, jobs :1051 and :911, mesh :1305, refinement :1568 |
| Database | `oncoscope/storage/db.py` | tables :56 to :168 |
| Frontend | `frontend/src/` | `viewer.tsx` (NiiVue), `mesh.tsx` (three.js), `new-analysis.tsx`, `research.tsx`, `system-view.tsx` |
| Portable demo | `docs/deployment/PORTABLE_DEMO.md` | SETUP.bat, START_DEMO.bat, STOP_DEMO.bat |
