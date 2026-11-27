"""Forward/backward smoke tests for the faithful SegResNetVAE configuration.

These verify the VAE branch behaves as documented in
docs/research/segresnet_vae_architecture_audit.md -- NOT a claim that
training this network reproduces the paper's reported numbers. One
synthetic tensor, one optimizer step, structural checks only. No real data,
no training.
"""
from __future__ import annotations

import torch
from monai.losses import DiceLoss

from oncoscope.models.baseline.segresnet_vae_faithful import build_faithful_segresnet_vae, combine_losses


def _tiny_input():
    torch.manual_seed(0)
    return torch.rand(1, 4, 32, 32, 32)


def test_train_mode_returns_tuple_with_grad_requiring_vae_loss():
    model = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    model.train()
    seg_pred, vae_loss = model(_tiny_input())
    assert seg_pred.shape == (1, 3, 32, 32, 32)
    assert vae_loss is not None
    assert vae_loss.requires_grad


def test_eval_mode_skips_vae_branch():
    model = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    model.eval()
    seg_pred, vae_loss = model(_tiny_input())
    assert seg_pred.shape == (1, 3, 32, 32, 32)
    assert vae_loss is None  # confirms the branch costs nothing at inference


def test_backward_pass_populates_vae_and_encoder_gradients():
    model = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    model.train()
    x = _tiny_input()
    target = torch.randint(0, 2, (1, 3, 32, 32, 32)).float()

    seg_pred, vae_loss = model(x)
    dice = DiceLoss(sigmoid=True, squared_pred=True, to_onehot_y=False, smooth_nr=0, smooth_dr=1e-5)(seg_pred, target)
    total = combine_losses(dice, vae_loss)
    total.backward()

    assert model.vae_fc1.weight.grad is not None
    encoder_grads = [p.grad for p in model.down_layers.parameters() if p.grad is not None]
    assert len(encoder_grads) > 0
    assert any(g.abs().sum().item() > 0 for g in encoder_grads)


def test_combine_losses_returns_seg_loss_alone_when_vae_loss_is_none():
    seg_loss = torch.tensor(0.42)
    assert combine_losses(seg_loss, None) is seg_loss
