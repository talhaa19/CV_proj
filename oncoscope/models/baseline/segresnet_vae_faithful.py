"""Faithful reimplementation option: Myronenko 2018's actual method, including
the training-time VAE regularization branch that the downloadable checkpoint
omits. Must be trained from scratch -- there is no pretrained checkpoint for
this configuration. Not trained in M1 (training is out of scope).

Fidelity requires more than just using this class -- see
docs/research/segresnet_vae_architecture_audit.md. In particular:
- vae_estimate_std=True is required for a proper learned-variance KL
  divergence term; MONAI's own default (False) silently falls back to a
  simplified fixed-std, mean-only regularization that is NOT what the paper
  describes.
- The VAE loss (KL + reconstruction) must be weighted down relative to the
  segmentation Dice loss when combined -- MONAI does not do this for you.
"""
from __future__ import annotations

import torch
from monai.networks.nets import SegResNetVAE

# A paper citing Myronenko 2018's approach reports weighting the combined VAE
# loss (KL + L2 reconstruction) by 0.1 relative to the Dice loss. Not
# independently re-verified against the original paper's Section 3 in this
# session -- treat as PARTIAL, confirm before reporting any trained result.
VAE_LOSS_WEIGHT = 0.1


def build_faithful_segresnet_vae(input_image_size=(224, 224, 144)) -> SegResNetVAE:
    return SegResNetVAE(
        input_image_size=input_image_size,
        vae_estimate_std=True,  # required for the paper's actual KL term -- see audit doc
        in_channels=4,
        out_channels=3,
        init_filters=16,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    )


def combine_losses(seg_loss: torch.Tensor, vae_loss: "torch.Tensor | None", vae_weight: float = VAE_LOSS_WEIGHT) -> torch.Tensor:
    """vae_loss is None at inference (the branch is skipped) -- segmentation
    loss alone in that case."""
    if vae_loss is None:
        return seg_loss
    return seg_loss + vae_weight * vae_loss
