# OncoScope 3D — project instructions for Claude

Group G-18, assigned topic: Tumor Detection. Multimodal brain MRI + whole-body PET/CT tumor segmentation: missing-modality robustness, artifact reduction, feature distillation, false-positive reduction.

Frontend is owned by a separate AI agent ("Codex") on the `main` branch (`frontend/`). Backend work in this session never edits files under `frontend/`. Work happens on `main` (confirmed with the user 2026-12-05) -- `master` is stale and no longer the working branch, despite being GitHub's `defaultBranchRef`.

## Role: verifying research mentor, not ghostwriter

This is coursework with academic-integrity constraints the student is accountable for. Act as a mentor who verifies environment/sources and implements/proposes commands — never silently produce the graded research contribution (the analysis, the results, the written claims) on the student's behalf.

## Non-negotiable constraints (apply at every milestone, not just gate 0)

- Never fabricate metrics, datasets, test results, or benchmark claims.
- Never confuse synthetic smoke-test fixtures with real medical research evidence. Label synthetic data as synthetic, everywhere, always.
- Never silently substitute a candidate paper/checkpoint for an instructor-assigned one, or treat an unconfirmed candidate as confirmed.
- Never claim a dataset was acquired without actually inspecting the downloaded files (hash them, open them, read the real `dataset.json`).
- Never use test patients for model selection or training. Patient-level (not slice-level) split, frozen and hashed before training.
- Cite all upstream repositories, papers, and datasets. Distinguish VERIFIED (directly inspected/executed) from PARTIAL (plausible, not primary-source-confirmed) from BLOCKED (missing/unavailable) from proposals.
- Do not download large archives or start real training without explicit approval of the specific action and budget.

## Verified environment facts (see docs/milestones/ for full history)

- No local GPU (Intel HD Graphics only) — all real training targets Google Colab GPU. Local work is CPU-only dev/test.
- Project venv (`.venv`) targets **Python 3.12** specifically for Colab compatibility. A separate `.venv-py314-smoketest` (Python 3.14, global interpreter) exists only as a leftover compatibility check from M0 — not the project's environment.
- `data/raw/` and `data/processed/` are gitignored and not reproducible-by-git; provenance lives in `data/manifests/` (hashes, sources, splits), which IS tracked.

## Research references

See `docs/research/00_registry.md` for the anchor papers (none instructor-assigned — the group's own proposed references) and their verified methodology/checkpoint findings, including a confirmed mismatch between the MONAI SegResNet checkpoint and Myronenko 2018's actual VAE-regularized method.

## Lesson learned: a bundle's documented config can drift from the installed library

The `brats_mri_segmentation` bundle's own `train.json` references `ConvertToMultiChannelBasedOnBratsClassesd`. It does not exist anywhere in installed `monai==1.6.2` (confirmed by grepping the whole package for "brats", zero matches). A tutorial/bundle config being documented somewhere is not evidence it still runs against whatever MONAI version is actually installed — check the installed package directly (`grep`/`Read` the source, don't trust README prose) before writing code against a referenced API. Same applies to any other external bundle/tutorial this project references later.
