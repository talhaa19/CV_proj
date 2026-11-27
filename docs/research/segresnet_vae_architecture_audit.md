# Architecture audit: MONAI `SegResNetVAE` vs. Myronenko 2018

Read the full source of `monai.networks.nets.segresnet` (both `SegResNet` and `SegResNetVAE`) directly rather than inferring behavior from the docstring. This audit exists because **using the class is not the same as reproducing the paper** -- several defaults and responsibilities are left to the caller.

## Encoder / decoder architecture — matches

`SegResNet.encode()` runs `convInit` then a `ResBlock`-based downsampling stack (`blocks_down=(1,2,2,4)`), capturing each stage's output in `down_x`. `decode()` upsamples and adds the matching `down_x` stage: `x = up(x) + down_x[i+1]` -- standard additive skip connections, not concatenation. `SegResNetVAE` inherits this unchanged.

## Training-time VAE regularization — present, but one critical default is wrong for fidelity

`SegResNetVAE._get_vae_loss()` branches on `vae_estimate_std`:
- `vae_estimate_std=True`: estimates both mean (`vae_fc1`) and std (`vae_fc2`, softplus), computes the proper closed-form Gaussian KL divergence: `0.5 * mean(mu^2 + sigma^2 - log(sigma^2) - 1)`.
- `vae_estimate_std=False` (**MONAI's default**): uses a fixed `vae_default_std=0.3`, and the "regularization" collapses to `mean(mu^2)` -- a mean-only L2 penalty, not a KL divergence with a learned posterior variance.

Our own web search found a paper citing Myronenko's approach that gives the KL term exactly in the `mu^2 + sigma^2 - log(sigma^2) - 1` form, i.e. a **learned** sigma — matching MONAI's `vae_estimate_std=True` path, not its default. **Fix applied**: `build_faithful_segresnet_vae()` now passes `vae_estimate_std=True` explicitly; it did not before this audit.

## Reconstruction loss — present

`vae_mse_loss = F.mse_loss(net_input, x_vae)`: the VAE branch reconstructs the *original input image* from the bottleneck, consistent with the paper's "autoencoder regularization" framing. MONAI uses MSE; the paper's exact phrasing (L2) is functionally the same quantity.

## KL divergence — present only when `vae_estimate_std=True` (see above)

## Loss weighting — NOT handled by the network class; must be done by the caller

`_get_vae_loss` returns `vae_reg_loss + vae_mse_loss` **unweighted**. The same secondary source cited above reports weighting the combined VAE loss by 0.1 relative to the Dice segmentation loss when following Myronenko's approach -- **not independently re-verified against the original paper's Section 3 in this session**, so treat the exact 0.1 figure as PARTIAL, not VERIFIED. `combine_losses()` was added to `segresnet_vae_faithful.py` to make this weighting an explicit, visible step rather than something a training loop could silently omit.

## Skip connections — matches (see encoder/decoder section)

## Input / output tensor contracts — differs from plain `SegResNet`, and this matters for integration

- `SegResNet.forward(x) -> Tensor` (segmentation logits only).
- `SegResNetVAE.forward(x) -> tuple[Tensor, Tensor | None]` — **always** a 2-tuple. Second element is the combined VAE loss scalar in training mode, `None` in eval mode.

Any shared evaluation/inference code written against `SegResNet`'s single-tensor contract (e.g. `oncoscope/evaluation/metrics.py`, which expects a plain prediction tensor) will break if handed a `SegResNetVAE` output without unpacking the tuple first. This is a loud failure (tuple has no `.sigmoid()`), not a silent one, but it must be handled explicitly wherever the two model classes are used interchangeably.

## Training vs. inference behavior — matches the paper's "free at deployment" claim

`forward()`: `if self.training: ... return x, vae_loss` else `return x, None`. The VAE branch's compute (and its parameters' forward cost) is skipped entirely at inference, confirmed by reading the code path, not assumed from the docstring.

## Tumor label transformations — unaffected by VAE vs. non-VAE choice

`ConvertToMultiChannelBasedOnBratsClassesd` (3 overlapping TC/WT/ET channels) is a data-pipeline step applied before either network sees the data; `out_channels=3` on both classes is sized to match it. No deviation here.

## Minor observation (not a project blocker)

MONAI's own docstring says `vae_nz` is "128 to represent mean, and 128 to represent std" for the default `vae_nz=256`. The actual code instantiates two *separate* full-width linear layers (`vae_fc1`, `vae_fc2`), each with `out_features=vae_nz` -- not one 256-dim vector split in half. This looks like a stale comment in MONAI itself; noted so nobody here gets confused chasing a mismatch that isn't ours to fix.

## Bottom line

Using `monai.networks.nets.SegResNetVAE` is necessary but not sufficient for a faithful reproduction of Myronenko 2018. Fidelity additionally requires: `vae_estimate_std=True` (now set), applying the ~0.1 auxiliary-loss weight when combining with the Dice loss (now a named, explicit function instead of an implicit training-loop detail), and correctly unpacking its 2-tuple output everywhere it's used. See `tests/test_segresnet_vae_audit.py` for forward/backward smoke tests that verify this behavior directly rather than assuming it from the source read.

Sources: [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) (original paper, not fully re-read line-by-line here), a secondary paper citing its KL formulation and 0.1 weighting (found via web search, not independently confirmed against the primary PDF), and direct reading of the installed `monai==1.6.2` source.
