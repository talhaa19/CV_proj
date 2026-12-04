# AdaMM Paper-to-Code Traceability Matrix

Directive section 8. Maps every equation/component in the AdaMM paper
(arXiv:2509.15017v2, read directly, Method §3.1-3.4) to this project's
re-implementation under `oncoscope/models/adamm/`. None of this code is
copied from the official repository (github.com/Quanato607/AdaMM has no
LICENSE file) -- every module below is written from the paper's own
equations, with honest notes where the paper's text underspecifies or its
HTML-extracted math is ambiguous.

| Paper component | Equation(s) | Code | Status | Notes |
|---|---|---|---|---|
| Encoder (init conv + 3x stride-2 downsampling) | §3.2 intro | `backbone.py::Encoder3D` | VERIFIED (shape/gradient tests) | Exposes every intermediate stage, not just the bottleneck, so GSME can reach the penultimate stage |
| Adapter Bank (15 combos, lightweight residual) | §3.2.1 | `backbone.py::AdapterBank`, `_ResidualAdapter` | VERIFIED | Gradient isolation to the selected adapter confirmed by test |
| Decoder (not shared between teacher/student) | §4.2 | `backbone.py::Decoder3D` | VERIFIED | Separate instances per branch, enforced by construction (`model.py`) |
| GraphNet3D (graph-node alignment) | Eq. 5-6 | `graph_module.py::GraphNet3D` | VERIFIED (shape, softmax-normalization, input-independence of anchors) | `n_nodes=32` default -- K not numerically stated in the sections read |
| Cross-Graph Enhancement | Eq. 7-8 | `graph_module.py::CrossGraphEnhancement`, `_GCNLayer` | VERIFIED (shape, gradient flow) | E's exact index convention (which side is transposed) is this module's own reading of a notation that doesn't fully resolve from the HTML extraction |
| Graph Refinement + Feature Reprojection | Eq. 9-14 | `graph_module.py::build_cross_graph_adjacency`, `GraphRefinementAndReprojection`, `_SimpleGAT` | VERIFIED (shape, gradient flow, adjacency symmetry/threshold) | Single-head GAT (head count unspecified in the read sections); documented cold-start characteristic: thresholded adjacency is provably empty for random/untrained features, so `cross_enhance.gcn_g` and `refine.gat.attn` receive exactly zero gradient at cold start (not a bug -- see `graph_module.py`'s own docstring) |
| GARM (full pipeline) | §3.2, Fig. 4 | `graph_module.py::GARM` | VERIFIED | Ties the three stages above together |
| GSME (global style matching) | Eq. 1-2 | `bbdm.py::global_style_matching_loss` | VERIFIED (zero-loss-for-identical-features, gradient flow, no-teacher-leak) but INTERPRETED | `G_t`'s exact relationship to the student's own G_enc/G_dec is ambiguous in the extracted text; this module's reading (G_t = teacher bottleneck, shared anchor for both branches) is documented as an interpretation, not a confirmed match to the official code |
| Discriminator + adversarial loss | Eq. 3 | `bbdm.py::BottleneckDiscriminator`, `adversarial_loss` | VERIFIED (shape, gradient, finite loss) but architecture not paper-specified | Discriminator's exact architecture is not given in the read text beyond "a discriminator D" -- implemented as a minimal 3-layer 3D conv classifier |
| BBDM combined loss | Eq. 4 | `bbdm.py::bbdm_loss` | VERIFIED | Arithmetic combination tested directly |
| Lesion-presence head | Eq. 15 | `lgrm.py::LesionPresenceHead` | VERIFIED | Lesion-type convention is the paper's own NET/ED/ET, not this project's existing WT/TC/ET -- reconciliation deferred to when real data/labels arrive |
| Presence-gated segmentation output | Eq. 16 | `lgrm.py::gate_segmentation_by_presence` | VERIFIED | Strict `>` threshold confirmed via an exactly-0.5 test case |
| Presence-disagreement weighting | Eq. 17 | `lgrm.py::presence_weights` | VERIFIED | |
| Weighted Dice + classification loss | Eq. 18-19 | `lgrm.py::lgrm_loss` | VERIFIED but INTERPRETED | Eq. 18's rendered weighted-Dice term shows no visible "1 -"; implemented as the standard `weight * (1 - soft_dice)` reading, documented as an interpretation of a likely equation-rendering artifact rather than a literal match |
| Joint objective | Eq. 20 | `model.py::joint_loss` | VERIFIED | Full teacher/student + GARM + BBDM + LGRM integration test passes, including a real optimizer step that measurably moves every parameter expected to move |
| Missing-modality sampling (15 combinations) | §3.2.1, Fig. 3 Stage A | `backbone.py::modality_mask_to_combination_id`, `N_COMBINATIONS` | VERIFIED | All 15 non-empty combinations confirmed reachable and distinct |
| Inference-time retained components | §3 intro | `model.py::AdaMMStudent` (student + adapter + GARM + LGRM only) | IMPLEMENTED (teacher/BBDM-discriminator correctly excluded from the student's own forward path) | Not yet exercised as a literal "inference-only" code path (no checkpoint to load yet) |
| Training schedule / optimizer / resumable execution | §4.2, directive §6/§12/§13 | `training.py::run_adamm_training`, `train_step`, `AdaMMTrainableBundle` | IMPLEMENTED BUT UNTESTED on real data (VERIFIED on synthetic tensors: 5/5 tests -- refuses real epochs without `allow_full_run`, trains + records CSV history, resumes at the correct epoch with history preserved, saves separate best/last checkpoints, a real epoch measurably moves encoder parameters) | Single joint optimizer over student+lesion_head+discriminator (Adam, matching the paper's own optimizer choice for the joint Eq. 20 loss) -- no separate adversarial-alternating schedule, since the paper's own loss formulation sums the adversarial term directly into one joint objective, not a GAN-style alternating min-max |
| 160x192x168 input resolution | §4.2 | `scripts/run_adamm_feasibility_probe.py` | VERIFIED feasible (CPU, synthetic data) | Real forward+backward pass at the paper's exact resolution: 53.1s, peak RSS ~5.19GB during forward (not merely "after backward," which understates the true peak -- see `artifacts/adamm_cpu/feasibility_probe.json`). Found and fixed two real non-cubic-shape bugs (GARM reprojection, GSME pooling) that only this resolution's non-cubic bottleneck exposed. At this measured per-step cost, the paper's own 1000-epoch schedule across a ~160-patient cohort is not feasible on this hardware (~2.3h/epoch) -- a reduced schedule will be required once real training starts, consistent with the directive's own expectation |

## What "VERIFIED" means here

Every module's correctness tests (29 passing across `tests/test_adamm_*.py`
as of this matrix's writing -- confirmed by an independent full-suite run,
174 passed/1 skipped project-wide, no regression to the pre-existing M1-M2-C
work) check shape correctness, gradient flow, and
documented mathematical properties on **synthetic tensors** -- they prove
the mechanism is wired correctly and produces finite, correctly-shaped,
differentiable output. They do **not** and cannot verify numerical
agreement with the (unavailable, uncopied) official implementation, nor do
they constitute a trained or evaluated model. No claim of trained
performance exists anywhere in this codebase for AdaMM as of this writing.
