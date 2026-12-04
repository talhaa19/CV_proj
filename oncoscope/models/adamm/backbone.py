"""Shared encoder/decoder backbone and Adapter Bank for AdaMM (paper Section
3.2 intro + 3.2.1). Re-implemented from the paper's description, not copied
from the official repo -- see oncoscope/models/adamm/__init__.py.

"The processed input x in R^{H x W x D x C} is first processed through 3D
convolutions to obtain initial features, then progressively reduced in
spatial dimension through three layers of stride=2 downsampling
convolutions." Generalization Features (GF) are this plain encoder's
bottleneck output. Combination-aware Features (CF) are GF further refined by
the Adapter Bank entry selected for the current modality-presence pattern
(Section 3.2.1: one lightweight 3D residual adapter per each of the 15
non-empty modality combinations out of 4 channels).

Teacher and student do NOT share decoder weights (paper Section 4.2,
explicit design choice) -- each gets its own Decoder3D instance.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

N_MODALITIES = 4
N_COMBINATIONS = 2 ** N_MODALITIES - 1  # 15, per Section 3.2.1


def modality_mask_to_combination_id(present: list[bool]) -> int:
    """Maps a 4-element present/absent list (e.g. [True, False, True, True])
    to a 1..15 combination id (bitmask value, never 0 -- an all-absent input
    is not a valid combination per the paper's own count)."""
    if not any(present):
        raise ValueError("at least one modality must be present -- an all-missing input is not one of the 15 combinations")
    combination_id = 0
    for i, p in enumerate(present):
        if p:
            combination_id |= 1 << i
    return combination_id


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Encoder3D(nn.Module):
    """Initial 3D conv + three stride=2 downsampling stages. Exposes every
    intermediate feature map (not just the bottleneck) so BBDM's GSME (Eq. 1)
    can access the penultimate stage's output as the paper requires."""

    def __init__(self, in_channels: int = N_MODALITIES, base_channels: int = 16):
        super().__init__()
        self.init_conv = _ConvBlock(in_channels, base_channels)
        self.down1 = _ConvBlock(base_channels, base_channels * 2, stride=2)
        self.down2 = _ConvBlock(base_channels * 2, base_channels * 4, stride=2)
        self.down3 = _ConvBlock(base_channels * 4, base_channels * 8, stride=2)
        self.bottleneck_channels = base_channels * 8

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Returns [init, stage1, stage2, bottleneck] -- stage2 is the
        "penultimate encoder features" GSME needs; bottleneck (last element)
        is GF."""
        init = self.init_conv(x)
        s1 = self.down1(init)
        s2 = self.down2(s1)
        bottleneck = self.down3(s2)
        return [init, s1, s2, bottleneck]


class _ResidualAdapter(nn.Module):
    """One lightweight 3D residual adapter (Section 3.2.1: "lightweight
    three-dimensional residual modules, whose parameter count is negligible
    compared to that of the backbone network")."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(channels, affine=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(channels, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(x + out)  # residual


class AdapterBank(nn.Module):
    """15 independent lightweight residual adapters, one per non-empty
    modality combination (Section 3.2.1). Each is instantiated regardless of
    whether every combination is seen often in training -- the paper notes
    this scale is fixed (15) and the added parameter/compute cost is
    negligible, so there is no lazy-instantiation complexity to add here."""

    def __init__(self, channels: int):
        super().__init__()
        self.adapters = nn.ModuleDict({str(i): _ResidualAdapter(channels) for i in range(1, N_COMBINATIONS + 1)})

    def forward(self, gf: torch.Tensor, combination_id: int) -> torch.Tensor:
        if not (1 <= combination_id <= N_COMBINATIONS):
            raise ValueError(f"combination_id must be in [1, {N_COMBINATIONS}], got {combination_id}")
        return self.adapters[str(combination_id)](gf)


class Decoder3D(nn.Module):
    """Mirrors Encoder3D with nearest-neighbor upsampling + conv (avoids
    ConvTranspose3d checkerboard artifacts) and skip connections from the
    matching encoder stage, standard U-Net style. Exposes the first
    decoder-stage output too (GSME's f_dec, Eq. 1)."""

    def __init__(self, bottleneck_channels: int, out_channels: int = 3):
        super().__init__()
        c = bottleneck_channels
        self.up1 = _ConvBlock(c + c // 2, c // 2)  # concat with encoder stage2 (c//2 channels)
        self.up2 = _ConvBlock(c // 2 + c // 4, c // 4)  # concat with encoder stage1 (c//4 channels)
        self.up3 = _ConvBlock(c // 4 + c // 8, c // 8)  # concat with encoder init (c//8 channels)
        self.out_conv = nn.Conv3d(c // 8, out_channels, kernel_size=1)

    @staticmethod
    def _upsample_to(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=like.shape[2:], mode="nearest")

    def forward(self, bottleneck: torch.Tensor, encoder_features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        init, s1, s2, _ = encoder_features
        d1 = self.up1(torch.cat([self._upsample_to(bottleneck, s2), s2], dim=1))  # Eq. 1's f_dec (first decoder conv output)
        d2 = self.up2(torch.cat([self._upsample_to(d1, s1), s1], dim=1))
        d3 = self.up3(torch.cat([self._upsample_to(d2, init), init], dim=1))
        logits = self.out_conv(d3)
        return logits, d1
