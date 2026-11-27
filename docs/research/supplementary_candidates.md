# Supplementary candidate literature (not yet selected as anchor references)

Surveyed because the project brief names four sub-problems but only 3 anchor papers were proposed, covering baseline + missing-modality. These fill in feature distillation and false-positive reduction with real, citable options; artifact reduction remains an open gap. None of this is an instructor assignment — these are candidates for the group to pick from, same framing as the 3 primary references.

## Feature distillation (missing-modality-aware)

- **MFD/MCTSeg/MMTSeg** (Kang et al.) — [arXiv:2404.14019](https://arxiv.org/abs/2404.14019). A "Multimodal Feature Distillation" module distills feature-level knowledge from a full-modality encoder into per-modality unimodal encoders. Evaluated on BraTS 2018/2020 (same overlap caveat applies). Code: [github.com/mkang315/MCTSeg](https://github.com/mkang315/MCTSeg).
- **CCSD** (Xie et al.) — [arXiv:2511.14599](https://arxiv.org/html/2511.14599v1). Teacher-free self-distillation: hierarchical modality self-distillation + decremental modality combination distillation (simulates gradual modality loss during training).
- **Anatomical Consistency Distillation** — [arXiv:2408.13733](https://arxiv.org/pdf/2408.13733). Pairs consistency distillation with a "Modality Feature Synthesis Block" that generates features for an absent modality.

These overlap conceptually with M3AE (also self-distillation-based) — worth deciding whether M3AE alone is sufficient or whether one of these is a better/complementary anchor for the "feature distillation" sub-problem specifically.

## False-positive reduction (whole-body PET/CT)

- **Peng et al. 2022** — [arXiv:2209.07705](https://arxiv.org/pdf/2209.07705v1.pdf). Two-stage: global segmentation + local refinement module explicitly targeting high-normal-uptake organs (brain, bladder) as FP sources. 1st place Dice at autoPET 2022. **Independently cited by the autoPET results paper itself** — see `autopet_2024.md`.
- **Sibille et al. 2022** — [arXiv:2210.08068](https://arxiv.org/pdf/2210.08068v1.pdf). Cascaded/ensembled CNNs; relabels output via connected-component analysis; also tried RNN/LSTM/GRU sequence models to cut FPs.
- **Rokuss et al. 2024** (autoPET-III benchmark) — reports Dice 68.40 with reduced FP volume vs. 57.61 for default nnU-Net — a concrete, recent target to compare against if the "improved model" targets autoPET.

## Artifact reduction — open gap

Search turned up only general reviews (MRI motion-artifact correction, PET denoising, CT metal-artifact reduction) with **no paper found that evaluates artifact correction's effect on downstream tumor segmentation specifically** — i.e., nothing pipeline-matched to this project yet. This needs a follow-up, more targeted search before the group can cite an anchor for this sub-problem. Flagged as **NOT STARTED**, not papered over with a loosely-related citation.
