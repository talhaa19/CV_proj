# autoPET challenge results paper (Gatidis et al., 2024)

- Citation: Gatidis, S., Früh, M., Fabritius, M.P. et al. Results from the autoPET challenge on fully automated lesion segmentation in oncologic PET/CT imaging. *Nature Machine Intelligence* 6, 1396-1405 (2024). [DOI:10.1038/s42256-024-00912-9](https://doi.org/10.1038/s42256-024-00912-9)
- Code: [github.com/lab-midas/autoPET](https://github.com/lab-midas/autoPET) (MIT license)
- Data: [FDG-PET-CT-Lesions on TCIA](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/), DOI:10.7937/gkr0-xv29

## Core methodology

Challenge-results analysis paper (not a single-method paper). Participants mostly submitted 3D U-Net-family architectures. The organizers' own two reference baselines, both in the repo:
- **nnU-Net baseline**: nnU-Net 3D fullres config, PET(SUV) + resampled CT as dual-channel input, 1000 epochs, lr 1e-4, 5-fold CV, needs 16GB VRAM.
- **MONAI U-Net baseline**: standard MONAI 3D U-Net, dual-channel PET(SUV)+CT, patches 128x128x32, batch 12, lr 1e-4 (Adam), 800 epochs.

An ensemble of the top-ranking participant algorithms outperformed any individual algorithm. Performance correlated with data quality/quantity and with **post-processing choices specifically aimed at false positives** (e.g., connected-component filtering) — directly relevant to this project's false-positive-reduction sub-problem.

## Verified: baseline weight availability

`github.com/lab-midas/autoPET/nnUNet_baseline/` contains `weights.zip` directly in the repo tree alongside `predict.py`, `process.py`, `Dockerfile` — **confirmed present**, matching the paper's own "Code availability" statement ("a trained baseline model... publicly available via GitHub... under the MIT licence"). Exact weights.zip size/format not yet inspected.

## Data access (cross-checked against M0 findings — consistent)

Training data (public, TCIA, same as M0) vs. the 150-study private test set (**not publicly available** — "Test data cannot be shared publicly," per the paper's own data-availability statement; would need to contact the organizers). Don't expect to benchmark against the official leaderboard's test set.

## Relevant citation for false-positive reduction

Paper's own reference list includes: Peng, Y., Kim, J., Feng, D. & Bi, L. "Automatic tumor segmentation via false positive reduction network for whole-body multi-modal PET/CT images" ([arXiv:2209.07705](https://arxiv.org/pdf/2209.07705v1.pdf)) — two-stage (global segmentation + local refinement) network, reported Dice 0.9324 on preliminary 2022 test data, 1st place that year. Independently cross-confirmed in our own search — see `supplementary_candidates.md`.
