"""Reference (non-faithful) baseline: MONAI's downloadable SegResNet checkpoint
config. See docs/research/myronenko_2018_segresnet_vae.md -- this is the plain
SegResNet backbone as actually configured in the MONAI bundle's train.json,
NOT Myronenko 2018's VAE-regularized method. Use only for integration/sanity
tests, never as independent generalization evidence (BraTS2018 patient-overlap
risk with MSD/BraTS eval data is unresolved).
"""
from __future__ import annotations

from monai.networks.nets import SegResNet

REFERENCE_CONFIG = dict(
    blocks_down=(1, 2, 2, 4),
    blocks_up=(1, 1, 1),
    init_filters=16,
    in_channels=4,
    out_channels=3,
    dropout_prob=0.2,
)


def build_reference_segresnet() -> SegResNet:
    """Matches configs/train.json from huggingface.co/MONAI/brats_mri_segmentation exactly."""
    return SegResNet(**REFERENCE_CONFIG)
