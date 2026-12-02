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

Channel order (audit-correction, M2-C): these functions receive the batch
AFTER oncoscope.preprocessing.transforms.build_distillation_training_transforms
has already reordered channels from MSD order to MONAI_BUNDLE_MODALITY_ORDER
(T1gd, T1w, T2w, FLAIR) via ReorderChannelsd. FLAIR's channel index here is
therefore MONAI_BUNDLE_MODALITY_ORDER.index('FLAIR') == 3, not 0. This
module deliberately keeps no second, independent modality-order constant --
it imports the one authoritative order from oncoscope.preprocessing.transforms
so the two can never silently diverge again the way the old FLAIR_CHANNEL=0
(an MSD-order assumption) diverged from the actual post-reorder tensor
layout, silently dropping T1gd instead of FLAIR during training.
"""
from __future__ import annotations

import torch

from oncoscope.preprocessing.transforms import MONAI_BUNDLE_MODALITY_ORDER

TRAINING_CHANNEL_ORDER = tuple(MONAI_BUNDLE_MODALITY_ORDER)
FLAIR_CHANNEL = TRAINING_CHANNEL_ORDER.index("FLAIR")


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
    Never mutates x in place.

    Audit-correction (M2-C): the noise tensor is now created on `x.device`
    with `x.dtype`. The previous version always allocated it via a bare
    `torch.randn(x.shape, generator=gen) * sigma` with no `device=`, which
    is a CPU tensor -- `x + noise` raises a device-mismatch RuntimeError
    the moment `x` is CUDA (every real GPU training step; never exercised
    before because no GPU was available in the authoring environment). A
    CPU-bound `torch.Generator` cannot drive a CUDA `torch.randn` call, so
    on CUDA this falls back to the ambient CUDA RNG (seeded once per run by
    set_seed in run_distillation_training) for the noise *values*
    themselves; the p_apply gate above still uses the passed-in generator
    either way, so whether noise is applied at all stays deterministic and
    testable on CPU.

    Call-order note: in oncoscope.models.improved.training.train_step this
    now runs BEFORE random_modality_dropout, not after. zero_channels sets
    dropped channels to exactly 0.0 unconditionally, so running dropout
    last guarantees an intentionally-missing modality is never left with
    added noise masquerading as real (if faint) signal -- the previous
    noise-after-dropout order could reintroduce exactly that into the
    channel the student was supposed to be unable to see."""
    gen = generator or torch.Generator().manual_seed(torch.initial_seed() % (2**31))
    if torch.rand((), generator=gen).item() >= p_apply:
        return x
    if x.is_cuda:
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype) * sigma
    else:
        noise = torch.randn(x.shape, generator=gen, dtype=x.dtype) * sigma
    return x + noise
