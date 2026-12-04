"""Bounded CPU correctness tests for LGRM (AdaMM paper Section 3.3, Eq.
15-19) -- synthetic tensors only."""
from __future__ import annotations

import torch

from oncoscope.models.adamm.lgrm import (
    N_LESION_TYPES,
    LesionPresenceHead,
    gate_segmentation_by_presence,
    lgrm_loss,
    presence_weights,
)


def test_lesion_presence_head_shapes_and_probability_ranges():
    head = LesionPresenceHead(in_channels=8)
    x = torch.randn(2, 8, 4, 4, 4)
    q, p_hat = head(x)
    assert q.shape == (2, N_LESION_TYPES, 4, 4, 4)
    assert p_hat.shape == (2, N_LESION_TYPES)
    assert torch.all((q >= 0) & (q <= 1))
    assert torch.all((p_hat >= 0) & (p_hat <= 1))


def test_lesion_presence_head_gradient_flow():
    head = LesionPresenceHead(in_channels=4)
    x = torch.randn(1, 4, 4, 4, 4, requires_grad=True)
    q, p_hat = head(x)
    (q.sum() + p_hat.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_gate_segmentation_zeroes_out_low_confidence_channels():
    seg = torch.ones(1, N_LESION_TYPES, 2, 2, 2)
    p_hat = torch.tensor([[0.9, 0.3, 0.5]])  # channel 0 above threshold, 1 below, 2 exactly at (not >)
    gated = gate_segmentation_by_presence(seg, p_hat, threshold=0.5)
    assert torch.all(gated[:, 0] == 1.0)
    assert torch.all(gated[:, 1] == 0.0)
    assert torch.all(gated[:, 2] == 0.0), "threshold is a strict >, so exactly 0.5 must be gated off"


def test_presence_weights_increase_with_disagreement():
    p_hat = torch.tensor([[1.0, 0.0, 0.5]])
    y_cls = torch.tensor([[0.0, 0.0, 0.5]])  # channel 0: confident false positive; channel 1: correct; channel 2: exact match
    w = presence_weights(p_hat, y_cls)
    assert w[0, 0] > w[0, 1], "a confident false positive must be weighted more than a correct prediction"
    assert torch.allclose(w[0, 2], torch.tensor(1.0)), "exact agreement gives the baseline weight of 1"


def test_lgrm_loss_is_near_zero_for_near_perfect_predictions():
    gt = (torch.rand(1, N_LESION_TYPES, 4, 4, 4) > 0.5).float()
    gt[0, :, 0, 0, 0] = 1.0  # guarantee each type is present somewhere, so y_cls is 1 for all types
    near_perfect = gt * 0.98 + (1 - gt) * 0.02
    p_hat_near_perfect = torch.ones(1, N_LESION_TYPES) * 0.98
    out = lgrm_loss(near_perfect, p_hat_near_perfect, near_perfect, p_hat_near_perfect, gt)
    assert out.total.item() < 0.3, f"near-perfect predictions should yield a small loss, got {out.total.item()}"


def test_lgrm_loss_gradient_flow_and_component_sum():
    q_full = torch.rand(1, N_LESION_TYPES, 4, 4, 4, requires_grad=True)
    p_hat_full = torch.rand(1, N_LESION_TYPES, requires_grad=True)
    q_miss = torch.rand(1, N_LESION_TYPES, 4, 4, 4, requires_grad=True)
    p_hat_miss = torch.rand(1, N_LESION_TYPES, requires_grad=True)
    gt = (torch.rand(1, N_LESION_TYPES, 4, 4, 4) > 0.5).float()
    out = lgrm_loss(q_full, p_hat_full, q_miss, p_hat_miss, gt)
    expected = out.dice_full + out.dice_miss + out.cls_full + out.cls_miss
    assert torch.allclose(out.total, expected, atol=1e-5)
    out.total.backward()
    for t in (q_full, p_hat_full, q_miss, p_hat_miss):
        assert t.grad is not None and torch.isfinite(t.grad).all()
