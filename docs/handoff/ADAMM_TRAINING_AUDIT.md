# AdaMM Real Training Run — Scientific Audit (2026-12-05)

Audit of the live training run (PID 5980, worker process; PID 16632 is the
PowerShell `Start-Process` launcher stub that stays alive at ~0% CPU — both
PIDs are expected, only 5980 does the actual compute). **Nothing in this
document modifies, restarts, or interrupts that process.** All checks below
are read-only (log/CSV/checkpoint file reads, loading checkpoints with
`torch.load` for inspection only). Observed at training's epoch 9/23 of the
student-distillation phase, ~13:05 on 2026-12-05.

## 1. Checkpoint integrity — VERIFIED

Loaded `teacher_main_best.pt`, `teacher_main_last.pt`, `student_main_best.pt`
directly (`torch.load`, inspect-only) and checked every tensor for
finiteness:

| Checkpoint | epoch | best_metric (val_loss) | tensor keys | total params | non-finite tensors |
|---|---|---|---|---|---|
| `teacher_main_best.pt` | 10 | 1.1651 | 30 | 728,595 | **0** |
| `teacher_main_last.pt` | 10 | 1.1651 | 30 | 728,595 | **0** |
| `student_main_best.pt` | 6 | 15.1413 | 184 | 14,530,969 | **0** |

No NaN/Inf anywhere in these checkpoints, and a full-log `grep -i "nan\|inf"`
across `artifacts/adamm_cpu/training.log` returns nothing. Checkpoint sizes
(8.8MB teacher, 75.3MB student) are consistent with the architecture
(student bundle = student + lesion head + discriminator; teacher alone is
much smaller) — not truncated or corrupted.

## 2. Teacher pretraining — VERIFIED genuinely completed and meaningfully loaded

`teacher_training_history.csv` has two `epoch=0` rows near the top — this
looks like a duplicate/resume artifact at first glance but is **not**: the
orchestration script (`scripts/run_adamm_main_training.py`) runs a
throwaway 1-epoch *probe* first (`run_id="teacher_probe"`, its own
checkpoint files, explicitly discarded afterward — "fresh instance" comment
at line 168) purely to measure per-epoch wall time for budget planning, then
starts the real `teacher_main` run from a **freshly re-initialized** model.
Both calls append to the same shared `teacher_training_history.csv` without
a `run_id` column, so the file visually looks like one run with a repeated
epoch 0. **This is a real, confirmed clarity bug worth fixing** (the CSV
should carry a `run_id`/`phase` column, same as the JSONL already does) —
but it does not indicate wasted or duplicated real training compute; it's a
logging presentation issue, not a training-correctness issue.

The real `teacher_main` run's own 11 rows (epoch 0→10) decrease
**monotonically**: train_loss 1.525 → 1.155, val_loss 1.495 → 1.165, with
train/val tracking each other closely throughout (no divergence, no
overfitting signature). `training.log` line 341 confirms
`"Loaded best teacher checkpoint from .../teacher_main_best.pt"` before
Phase 2 began, and the teacher's parameters are explicitly frozen
immediately after (`requires_grad_(False)`, `teacher.eval()`,
`run_adamm_main_training.py` lines 177-179) — so the student is distilling
against a genuinely-trained, non-random, frozen teacher, satisfying the
directive's explicit requirement.

## 3. Student distillation — CONFIRMED real, underlying scientific bug found

### 3a. The joint loss's adversarial term is sign-inverted relative to a real minimax game

`oncoscope/models/adamm/bbdm.py::adversarial_loss` computes:

```
L_adv = log(1 - D(teacher)) + log(D(student))
```

Both `log(1-D_teacher)` and `log(D_student)` are logs of probabilities in
`(0,1)`, so **both terms are always ≤ 0 by construction** — the sum is
always non-positive, and can swing arbitrarily negative as either
probability approaches 0/1. This single fact fully explains two things the
directive's audit prompt specifically flagged:

- **The large swing in the logged per-step `loss` values** (e.g.
  `training_progress.jsonl` step 121 of epoch 9: `bbdm=318.6`, two steps
  later `bbdm=1.8`) — the adversarial term dominates the much smaller and
  stable `mse` (~0.01) and `lgrm` (~4) terms by one to two orders of
  magnitude, so the joint loss's volatility is almost entirely driven by
  this one unbounded term, not by the segmentation-relevant terms.
- **The occasional negative total loss** (e.g. `step 124 loss=-2.59`,
  `step 84 loss=-4.6698` in the log) — `bbdm_loss.total = lambda_adv * adv + gsme.loss`;
  when `adv` swings very negative and `gsme.loss` doesn't offset it, the
  whole joint loss goes negative. **This is not a bug in float arithmetic
  or a crash — it is a direct, arithmetically inevitable consequence of
  minimizing a sum of two always-nonpositive log-probability terms.**

### 3b. The real design bug: one optimizer jointly minimizing both sides of what should be a minimax game

`oncoscope/models/adamm/training.py::run_adamm_training` builds exactly one
`torch.optim.Adam(bundle.parameters(), lr=...)` over
`AdaMMTrainableBundle` (student + lesion_head + **discriminator**, line
123), and `train_step` does one `backward()` + one `optimizer.step()` over
the single scalar `out.total` (joint_loss), which includes `L_adv` (line
73-74).

A correct adversarial/GAN-style training step requires the discriminator
to try to **maximize** separation while the generator (here, the student)
tries to **minimize** that separation — a minimax game, not a joint
minimization of one shared scalar. Concretely, minimizing
`log(1-D_teacher) + log(D_student)` with a single joint gradient step does
the following to each side:

- **Discriminator parameters**: pushes `D_teacher → 1` and `D_student → 0`
  — this direction is actually *correct* for a discriminator learning to
  tell real (teacher) from fake (student) apart.
- **Student parameters** (which also appear inside `D_student`, via
  `f_garm_student`): the *same* joint minimization pushes the student's
  GARM features toward making `D_student → 0` too — i.e., the student is
  being optimized to look **more** distinguishable from the teacher, not
  less. A correctly-implemented adversarial student objective would instead
  want to **maximize** `log(D_student)` (fool the discriminator into
  mistaking it for the teacher), which requires either a separate
  optimizer step with the opposite sign for the student's path, or a
  gradient-reversal layer at the GARM→discriminator boundary. Neither
  exists here.

**Confirmed implication**: as currently wired, the adversarial term is not
implementing the paper's intended minimax distillation signal at all — it
is simultaneously (a) correctly training the discriminator to separate
teacher/student, and (b) incorrectly training the student to cooperate with
that separation rather than fight it, which actively works against the
distillation goal for whatever fraction of the gradient flows through this
path. This is very likely the dominant cause of the loss volatility
observed, **not** an artifact of this being real (vs. synthetic) data, and
**not** something that resolves itself with more epochs — the pathology is
structural, not a transient optimization issue.

**Not fixed in the running process** (directive: "do not modify, restart
the active training process"). A correct fix — e.g., a separate
discriminator optimizer with a standard BCE-style bounded loss, plus a
sign-flipped (or gradient-reversed) adversarial term for the student's own
objective — is scoped as explicit follow-up work, not applied retroactively
to this run's checkpoints.

### 3c. Checkpoint selection by joint val_loss is NOT scientifically appropriate

`run_adamm_training`'s `best_metric` (line 125, 186) is the mean joint
`val_loss` across the validation set — exactly the same unbounded,
adversarial-term-dominated quantity audited above. Since `bbdm` (and within
it, the unbounded `adv` term) numerically dominates `lgrm` (the actual
presence-weighted Dice+BCE segmentation loss — the metric that reflects
real segmentation quality) by 1-2 orders of magnitude, **"best" under this
criterion is substantially "whichever epoch's adversarial term happened to
swing most negative," not "whichever epoch segments best."** `
student_main_best.pt` (epoch 6, val_loss=15.14) may or may not be a better
*segmentation* checkpoint than, say, epoch 8 or 9 — joint val_loss cannot
tell us that.

**Scientifically correct alternative, not applied to the running
experiment**: select best-checkpoint by the LGRM component alone (or, once
real evaluation runs, by validation Dice on the held-out val cohort), not
by the dominated joint scalar. `scripts/run_adamm_evaluation.py` should be
used to re-rank the saved checkpoints by real Dice once training finishes,
rather than trusting `student_main_best.pt`'s label at face value.

## 4. Modality-combination coverage — CONFIRMED NOT 15/15, only 1/15

`scripts/run_adamm_main_training.py::_collate_student` (line 107-117) is
**hardcoded**:

```python
x_missing[:, 0] = 0.0
combination_id = modality_mask_to_combination_id([False, True, True, True])
```

Channel index 0 is **T1** under this project's own
`PRETREAT_MODALITY_ORDER = ["T1", "T1Gd", "T2", "FLAIR"]`
(`oncoscope/preprocessing/adamm_transforms.py:44`) — **not** FLAIR, despite
the code's own comment claiming "missing-FLAIR-focused." This is a second,
independent, confirmed bug: the comment is simply wrong about which
modality is being zeroed.

More importantly for the audit's actual question: **every single training
step across all 23 student epochs uses the identical fixed combination_id**
(always "T1 missing, T1Gd/T2/FLAIR present"). The `AdapterBank`'s other 14
residual adapters (for the other 14 non-empty 4-modality combinations) are
never selected, never receive gradient, and remain at their random
initialization throughout this entire run. **Coverage of the 15 modality
combinations the directive asks about is 1/15, not 15/15.**

**Implication, stated plainly for the submission documentation**: the
exported student checkpoint from this run will only be meaningfully able to
handle one specific missing-modality scenario (missing T1) at deployment
time. Inference requests presenting any of the other 14 missing-modality
combinations would route through an untrained (random-weight) adapter and
should not be expected to produce meaningful segmentations — this must be
disclosed as a known, confirmed limitation in the final submission
documentation and the Codex frontend handoff doc, not silently assumed away
by the architecture's theoretical 15-combination design. Correctly fixing
this (sampling a different combination_id per step/batch, covering all 15
over the course of training) is realistic follow-up work, not something
this run's remaining budget can retroactively provide.

## 5. Finite parameters/gradients where evidence exists — VERIFIED

Section 1's checkpoint load confirms all saved parameters are finite.
`training.log` and `training_progress.jsonl` show no NaN/Inf losses at any
logged step across the full run so far (teacher + student phases). Gradient
values themselves are not persisted anywhere (expected — no training code
in this project saves raw gradients), so "finite gradients" is verified only
indirectly, via the absence of any NaN/Inf propagating into the loss or the
checkpointed parameters at every logged step — which is the strongest
evidence available without modifying the running process to add gradient
logging.

## Summary table

| Audit question | Finding |
|---|---|
| Teacher pretraining genuinely completed | **VERIFIED** — 11 real epochs, monotonic loss decrease, real (non-probe) run |
| Teacher weights meaningful and correctly loaded | **VERIFIED** — loaded from `teacher_main_best.pt` before Phase 2, frozen correctly |
| Optimizer updates / LR | **VERIFIED** — Adam, lr=1e-4, 137 updates/epoch matching the 137-patient train split, batch size 1 |
| Train/val loss trends | **VERIFIED** (teacher: smooth monotonic decrease); **CONFIRMED PATHOLOGICAL** (student: volatile, occasionally negative, due to §3a-3b) |
| Checkpoint integrity | **VERIFIED** — all inspected tensors finite, sizes consistent with architecture |
| Coverage of 15 modality combinations | **CONFIRMED NOT MET** — 1/15 only, hardcoded, mislabeled comment |
| Finite parameters/gradients | **VERIFIED** (parameters directly; gradients only indirectly, via loss/parameter finiteness) |
| Is the negative/volatile student loss expected from the adversarial objective | **CONFIRMED** — arithmetically inevitable given the unbounded, always-nonpositive `L_adv` formulation (§3a), worsened by a structurally incorrect single-optimizer joint minimization that does not implement a real minimax game (§3b) |
| Is best-checkpoint-by-joint-val_loss appropriate | **CONFIRMED NOT APPROPRIATE** — the metric is dominated by the adversarial term, not segmentation quality (§3c); re-rank by real Dice once evaluation runs |

## Explicit non-actions (by directive instruction)

- The running training process (PID 5980, wrapped by launcher PID 16632)
  was not interrupted, restarted, or modified.
- `bbdm.py` and `training.py` were not edited to fix §3a/§3b — those are
  real, confirmed bugs, but fixing them now would not propagate to the
  already-running process and risks confusion about which code version
  produced the checkpoints being evaluated. Fix is scoped as explicit,
  disclosed follow-up work for a future training cycle, not applied here.
- Checkpoint selection (`*_best.pt` vs `*_last.pt`) was not overridden.
  `scripts/run_adamm_evaluation.py` (see
  `docs/handoff/ADAMM_EXECUTION_PROGRESS.md`) will re-rank by real Dice once
  it runs against the held-out val/test cohorts, which is the scientifically
  correct way to pick a deployment checkpoint — not this document's job.
