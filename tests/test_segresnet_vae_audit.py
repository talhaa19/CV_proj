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


def test_gradient_reaches_every_parameter_group_with_default_weight():
    """Precise check (Gate 2): with the default vae_weight, gradients must
    reach the encoder, the segmentation decoder, AND the VAE-exclusive
    layers (vae_down/vae_fc1/vae_fc2/vae_fc3/vae_fc_up_sample/vae_conv_final)
    -- not just "some" encoder parameter as the earlier, looser test checked."""
    model = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    model.train()
    x = _tiny_input()
    target = torch.randint(0, 2, (1, 3, 32, 32, 32)).float()

    seg_pred, vae_loss = model(x)
    dice = DiceLoss(sigmoid=True, squared_pred=True, to_onehot_y=False, smooth_nr=0, smooth_dr=1e-5)(seg_pred, target)
    combine_losses(dice, vae_loss).backward()

    def has_nonzero_grad(module) -> bool:
        return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())

    assert has_nonzero_grad(model.down_layers), "encoder got no gradient"
    assert has_nonzero_grad(model.up_layers), "segmentation decoder got no gradient"
    assert has_nonzero_grad(model.conv_final), "segmentation output head got no gradient"
    assert has_nonzero_grad(model.vae_down), "VAE compression layer got no gradient"
    assert model.vae_fc1.weight.grad is not None and model.vae_fc1.weight.grad.abs().sum().item() > 0
    assert model.vae_fc2.weight.grad is not None and model.vae_fc2.weight.grad.abs().sum().item() > 0, (
        "vae_fc2 (the learned-std branch) got no gradient -- check vae_estimate_std is actually True"
    )
    assert has_nonzero_grad(model.vae_fc_up_sample), "VAE upsampling path got no gradient"
    assert has_nonzero_grad(model.vae_conv_final), "VAE reconstruction head got no gradient"


def test_vae_exclusive_layers_get_no_gradient_if_vae_loss_is_dropped():
    """Demonstrates why combine_losses() exists: backpropagating the
    segmentation loss alone (bypassing combine_losses, as someone integrating
    this model carelessly might) leaves the VAE-exclusive layers completely
    disconnected from the graph -- .grad stays None, not just small."""
    model = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    model.train()
    x = _tiny_input()
    target = torch.randint(0, 2, (1, 3, 32, 32, 32)).float()

    seg_pred, vae_loss = model(x)
    dice = DiceLoss(sigmoid=True, squared_pred=True, to_onehot_y=False, smooth_nr=0, smooth_dr=1e-5)(seg_pred, target)
    dice.backward()  # deliberately NOT using combine_losses

    assert model.vae_fc1.weight.grad is None
    assert all(p.grad is None for p in model.vae_conv_final.parameters())
    # the shared encoder still gets gradient, from the segmentation path alone
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.down_layers.parameters())


def test_vae_fc_layer_size_depends_on_input_image_size_not_transferable_across_patch_sizes():
    """Gate 2 finding: the VAE branch's linear layers are sized from
    input_image_size at construction time. A model built for one patch size
    cannot load weights from -- or be reused at -- a different patch size
    without re-instantiating these layers. The segmentation backbone
    (plain convs) has no such restriction; only the VAE flatten/fc path does."""
    small = build_faithful_segresnet_vae(input_image_size=(32, 32, 32))
    large = build_faithful_segresnet_vae(input_image_size=(64, 64, 64))
    assert small.vae_fc1.in_features != large.vae_fc1.in_features
    # confirm the backbone conv layer PARAMETER SHAPES are identical regardless
    # of patch size -- only the VAE fc path depends on input_image_size
    small_shapes = [p.shape for p in small.convInit.parameters()]
    large_shapes = [p.shape for p in large.convInit.parameters()]
    assert small_shapes == large_shapes
