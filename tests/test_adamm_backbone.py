"""Bounded CPU correctness tests for the AdaMM backbone (encoder, decoder,
Adapter Bank) -- synthetic tensors only, Section 3.2 intro + 3.2.1."""
from __future__ import annotations

import pytest
import torch

from oncoscope.models.adamm.backbone import (
    N_COMBINATIONS,
    AdapterBank,
    Decoder3D,
    Encoder3D,
    modality_mask_to_combination_id,
)


def test_modality_mask_to_combination_id_covers_all_15_and_rejects_empty():
    seen = set()
    for a in (False, True):
        for b in (False, True):
            for c in (False, True):
                for d in (False, True):
                    present = [a, b, c, d]
                    if not any(present):
                        with pytest.raises(ValueError):
                            modality_mask_to_combination_id(present)
                        continue
                    seen.add(modality_mask_to_combination_id(present))
    assert seen == set(range(1, N_COMBINATIONS + 1)), "all 15 non-empty combinations must map to distinct ids 1..15"


def test_encoder_produces_four_stages_with_correct_downsampling():
    encoder = Encoder3D(in_channels=4, base_channels=8)
    x = torch.randn(1, 4, 16, 16, 16)
    stages = encoder(x)
    assert len(stages) == 4
    init, s1, s2, bottleneck = stages
    assert init.shape == (1, 8, 16, 16, 16)
    assert s1.shape == (1, 16, 8, 8, 8)
    assert s2.shape == (1, 32, 4, 4, 4)
    assert bottleneck.shape == (1, 64, 2, 2, 2)
    assert encoder.bottleneck_channels == 64


def test_adapter_bank_selects_the_right_adapter_and_preserves_shape():
    channels = 16
    bank = AdapterBank(channels)
    assert len(bank.adapters) == N_COMBINATIONS
    gf = torch.randn(1, channels, 4, 4, 4)
    cf_a = bank(gf, combination_id=1)
    cf_b = bank(gf, combination_id=2)
    assert cf_a.shape == gf.shape
    assert not torch.equal(cf_a, cf_b), "different combination ids must route to different (independently initialized) adapters"
    with pytest.raises(ValueError):
        bank(gf, combination_id=0)
    with pytest.raises(ValueError):
        bank(gf, combination_id=16)


def test_adapter_bank_gradients_only_update_the_selected_adapter():
    channels = 8
    bank = AdapterBank(channels)
    gf = torch.randn(1, channels, 4, 4, 4)
    out = bank(gf, combination_id=3)
    out.sum().backward()
    for combo_id, adapter in bank.adapters.items():
        grads = [p.grad for p in adapter.parameters()]
        if combo_id == "3":
            assert all(g is not None for g in grads), "the selected adapter must receive gradients"
        else:
            assert all(g is None for g in grads), "an unselected adapter must receive no gradient this step"


def test_decoder_reconstructs_original_spatial_size():
    encoder = Encoder3D(in_channels=4, base_channels=8)
    decoder = Decoder3D(bottleneck_channels=encoder.bottleneck_channels, out_channels=3)
    x = torch.randn(1, 4, 16, 16, 16)
    stages = encoder(x)
    logits, f_dec = decoder(stages[-1], stages)
    assert logits.shape == (1, 3, 16, 16, 16)
    assert f_dec.shape[2:] == stages[2].shape[2:]  # first decoder stage matches encoder stage2's spatial size


def test_encoder_decoder_gradient_flow_end_to_end():
    encoder = Encoder3D(in_channels=4, base_channels=8)
    decoder = Decoder3D(bottleneck_channels=encoder.bottleneck_channels, out_channels=3)
    x = torch.randn(1, 4, 16, 16, 16, requires_grad=True)
    stages = encoder(x)
    logits, _ = decoder(stages[-1], stages)
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for module in (encoder, decoder):
        for name, p in module.named_parameters():
            assert p.grad is not None, f"{name} received no gradient"
            assert torch.isfinite(p.grad).all()
