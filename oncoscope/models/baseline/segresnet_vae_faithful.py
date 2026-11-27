"""Faithful reimplementation option: Myronenko 2018's actual method, including
the training-time VAE regularization branch that the downloadable checkpoint
omits. Must be trained from scratch -- there is no pretrained checkpoint for
this configuration. Not trained in M1 (training is out of scope).
"""
from __future__ import annotations

from monai.networks.nets import SegResNetVAE


def build_faithful_segresnet_vae(input_image_size=(224, 224, 144)) -> SegResNetVAE:
    return SegResNetVAE(
        input_image_size=input_image_size,
        in_channels=4,
        out_channels=3,
        init_filters=16,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    )
