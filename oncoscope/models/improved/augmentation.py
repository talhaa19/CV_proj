"""Training-time augmentations for the missing-modality distillation student,
each justified by a specific finding in docs/handoff/07_EXPERIMENTAL_RESULTS.md
(M2-B Task 3), not applied speculatively:

- Modality dropout, weighted toward dropping FLAIR: that experiment found
  missing-FLAIR is the single most severe, most patient-dependent failure
  mode measured (WT Dice drop of 28-58 points across the 2 patients
  measured there).
- Gaussian noise augmentation: the same experiment measured a real,
  substantial Gaussian-noise sensitivity (WT Dice 0.92->0.60 and 0.78->0.65
  at sigma=25 on raw intensities).

Both operate on already-normalized tensors (post `NormalizeIntensity`), not
raw intensities -- the noise sigma here is therefore on a different, smaller
scale than the sigma=25 used in the M2-B robustness experiment, which
corrupted raw pre-normalization intensities. Documented explicitly so the
two numbers are never confused with each other.
"""
from __future__ import annotations

import torch

MODALITY_ORDER = ("FLAIR", "T1w", "t1gd", "T2w")  # matches dataset.json / REFERENCE_CONFIG in_channels order
FLAIR_CHANNEL = 0


def zero_channels(x: torch.Tensor, channel_indices: list[int]) -> torch.Tensor:
    """Returns a copy of x with the given channel indices (dim=1, the
    modality/channel axis for a (B, C, H, W, D) tensor) zeroed. Never
    mutates the input in place -- the teacher's clean copy and the
    student's corrupted copy must not alias the same storage."""
    out = x.clone()
    out[:, channel_indices, ...] = 0.0
    return out


def random_modality_dropout(
    x: torch.Tensor,
    p_drop_any: float = 0.5,
    flair_weight: float = 0.6,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """With probability p_drop_any, zero exactly one modality channel for
    this sample; FLAIR is chosen with probability `flair_weight` among the
    "which channel" draws (missing-FLAIR-focused per the measured failure),
    the remaining channels share the rest uniformly. Returns (corrupted_x,
    dropped_channel_indices) -- an empty list means nothing was dropped.
    Operates on the whole batch identically (this project's loaders use
    batch size 1 for patch-based 3D training; a per-sample-in-batch version
    would need a loop over dim 0, not needed at batch size 1)."""
    gen = generator or torch.Generator().manual_seed(torch.initial_seed() % (2**31))
    if torch.rand((), generator=gen).item() >= p_drop_any:
        return x, []
    n_channels = x.shape[1]
    if torch.rand((), generator=gen).item() < flair_weight:
        chosen = FLAIR_CHANNEL
    else:
        others = [c for c in range(n_channels) if c != FLAIR_CHANNEL]
        chosen = others[torch.randint(0, len(others), (1,), generator=gen).item()]
    return zero_channels(x, [chosen]), [chosen]


def gaussian_noise_augmentation(
    x: torch.Tensor,
    p_apply: float = 0.3,
    sigma: float = 0.05,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """With probability p_apply, adds N(0, sigma^2) noise to x (already
    normalized -- sigma=0.05 is on that scale, see module docstring).
    Never mutates x in place."""
    gen = generator or torch.Generator().manual_seed(torch.initial_seed() % (2**31))
    if torch.rand((), generator=gen).item() >= p_apply:
        return x
    noise = torch.randn(x.shape, generator=gen) * sigma
    return x + noise
