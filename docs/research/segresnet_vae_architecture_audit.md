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

WT/TC/ET conversion (3 overlapping channels) is a data-pipeline step applied before either network sees the data; `out_channels=3` on both classes is sized to match it. No deviation here. (Note: this is `oncoscope.preprocessing.transforms.convert_msd_brain_label_to_tc_wt_et`, implemented ourselves -- the bundle's own documented `ConvertToMultiChannelBasedOnBratsClassesd` transform does not exist in installed `monai==1.6.2`, see `myronenko_2018_segresnet_vae.md`.)

## Gradient propagation — verified precisely, not just "some gradient exists"

`tests/test_segresnet_vae_audit.py::test_gradient_reaches_every_parameter_group_with_default_weight` confirms, with the default `vae_weight=0.1`, that gradients reach ALL of: the encoder (`down_layers`), the segmentation decoder (`up_layers`, `conv_final`), AND every VAE-exclusive layer (`vae_down`, `vae_fc1`, `vae_fc2`, `vae_fc_up_sample`, `vae_conv_final`) -- not just the one or two layers the earlier, looser version of this test happened to check.

`vae_fc2` specifically receiving gradient confirms `vae_estimate_std=True` is actually active end-to-end (if it were silently `False`, `vae_fc2` would never appear in the forward computation at all and would never receive gradient).

A companion test (`test_vae_exclusive_layers_get_no_gradient_if_vae_loss_is_dropped`) confirms the failure mode this guards against: calling `dice_loss.backward()` directly, bypassing `combine_losses()`, leaves every VAE-exclusive parameter's `.grad` at `None` (not small -- genuinely disconnected from the graph), while the shared encoder still gets gradient from the segmentation path alone. This is why `combine_losses()` exists as a named, visible step rather than leaving loss combination to be reimplemented ad hoc per training script.

## Patch size and channel width: where reducing them does and doesn't deviate from the paper

**Channel width (`init_filters`)**: our config uses `init_filters=16`, matching the MONAI bundle's own `train.json` exactly (MONAI's class *default* is actually `init_filters=8`, lower than what the bundle itself uses). We have not deviated here. If compute constraints ever force `init_filters` down from 16, that is a real capacity reduction (every stage's channel count is `init_filters * 2^i`) and must be disclosed as such -- it changes the model, not just its input size.

**Patch size (`input_image_size` / training ROI)**: this is where "compute-adapted" and "exact" reproduction genuinely diverge, and it is mechanically different from channel width:
- The segmentation backbone (`SegResNet`'s conv/norm/ResBlock stack) is spatial-size-agnostic -- convolutions don't care how large the input is. Verified directly: `test_vae_fc_layer_size_depends_on_input_image_size_not_transferable_across_patch_sizes` constructs the faithful model at two different `input_image_size` values and confirms `convInit`'s parameter shapes are identical both times.
- The VAE branch is NOT size-agnostic. `SegResNetVAE.__init__` computes `fc_insize` from `input_image_size` and sizes `vae_fc1`/`vae_fc2`/`vae_fc3` accordingly (confirmed: `vae_fc1.in_features` differs between a 32^3 and a 64^3 construction). **A model instantiated for one patch size cannot load weights trained at a different patch size, and the two are not interchangeable at inference** -- this is a real, mechanical constraint on any patch-size sweep (Gate 5's compute-feasibility benchmark), not just a training-time preference.
- A smaller training patch than the bundle's documented 224x224x144 (e.g. a T4-targeted 128x128x96) gives the model less spatial context per step and makes the VAE's reconstruction target a smaller sub-volume -- a real, disclosed reduction in effective task difficulty relative to the bundle's own config. This has not been independently re-verified against whatever exact patch size the *original 2018 paper* itself used (only against the MONAI bundle's documented config); treat "224x224x144" as the bundle's reference point, not a confirmed claim about the paper's own original setting.

**Conclusion for this project**: any run at a patch size other than the bundle's 224x224x144 is a **compute-adapted reproduction**, not an exact one, and must say so next to its results. The faithful/exact configuration (channel widths + `vae_estimate_std=True` + correct loss weighting) is about the *architecture and loss*; patch size is a separate, independently-disclosed axis of deviation.

## Minor observation (not a project blocker)

MONAI's own docstring says `vae_nz` is "128 to represent mean, and 128 to represent std" for the default `vae_nz=256`. The actual code instantiates two *separate* full-width linear layers (`vae_fc1`, `vae_fc2`), each with `out_features=vae_nz` -- not one 256-dim vector split in half. This looks like a stale comment in MONAI itself; noted so nobody here gets confused chasing a mismatch that isn't ours to fix.

## Bottom line

Using `monai.networks.nets.SegResNetVAE` is necessary but not sufficient for a faithful reproduction of Myronenko 2018. Fidelity additionally requires: `vae_estimate_std=True` (now set), applying the ~0.1 auxiliary-loss weight when combining with the Dice loss (now a named, explicit function instead of an implicit training-loop detail), and correctly unpacking its 2-tuple output everywhere it's used. See `tests/test_segresnet_vae_audit.py` for forward/backward smoke tests that verify this behavior directly rather than assuming it from the source read.

Sources: [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) (original paper, not fully re-read line-by-line here), a secondary paper citing its KL formulation and 0.1 weighting (found via web search, not independently confirmed against the primary PDF), and direct reading of the installed `monai==1.6.2` source.
