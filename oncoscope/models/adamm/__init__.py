"""AdaMM re-implementation (instructor-approved primary methodology, 2026-12-05).

Zhu, Chen, Chen, Jiang, Zhou, Wang, Qin, Wang, Tian, "No Modality Left
Behind: Adapting to Missing Modalities via Knowledge Distillation for Brain
Tumor Segmentation", Medical Image Analysis 112, Article 104108 (2026).
DOI: 10.1016/j.media.2026.104108. Author-accepted manuscript read directly
at https://arxiv.org/html/2509.15017v2 (Method sections 3.1-3.4, Experiments
4.1-4.3 and 4.5).

This package re-implements the architecture from the paper's own equations.
The official repository (github.com/Quanato607/AdaMM) has no LICENSE file
(confirmed: no GitHub license detection, no releases) -- its source is not
copied or vendored here; its file/class names were browsed only to validate
this package's module decomposition (AdaGEM.py -> graph_module.py,
discriminator.py -> bbdm.py, unet.py -> backbone.py), never its code text.

See docs/handoff/00_REQUIREMENTS_TRACEABILITY.md and (once written)
docs/research/adamm_traceability.md for the paper-equation-to-code map this
directive's section 8 requires.
"""
