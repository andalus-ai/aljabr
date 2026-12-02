# Stable Diffusion UNet family topology

`StableDiffusionUNetConfig` is the explicit model-family contract for the
conventional Diffusers `UNet2DConditionModel` topology used by Stable
Diffusion 1.x/2.x. It is intentionally separate from the general-purpose
`UNet2DConditionalConfig`.

## Included profiles

| Profile | Latent channels | Block channels | Cross-attention dimension |
| --- | ---: | --- | ---: |
| Stable Diffusion 1.x baseline | 4 | 320, 640, 1280, 1280 | 768 |
| Stable Diffusion 2.x baseline | 4 | 320, 640, 1280, 1280 | 1024 |

Both profiles describe four down stages (three cross-attention stages and a
final ResNet-only stage), two ResNet blocks per down stage, a two-ResNet
cross-attention mid block, and a reversed four-stage up path with three
ResNet blocks per up stage. Each down stage except the final one owns a
downsampler; each up stage except the final one owns an upsampler.

The config records transformer depth, attention head count, normalization
groups, and timestep embedding width explicitly. Stage arrays must have the
same length, channels must satisfy GroupNorm and attention divisibility, and
conditional profiles must contain cross-attention.

## Compatibility boundary

This increment defines the canonical family topology and immutable stage
plans. It does not yet instantiate a checkpoint-compatible UNet or imply
that the generic `UNet2DConditional` can consume these plans. The next
architecture increment must implement Diffusers-compatible block ownership,
skip capture/consumption, down/up sampling parameterization, and exact module
registration paths before a whole-UNet checkpoint mapper can be considered
valid.

Only additive ResNet timestep injection is accepted in this profile because
that is the variant covered by the current ResNet mapper. Other model variants
must use explicit family configurations rather than silently falling back.


## Executable up block

`StableDiffusionUpBlock2D` mirrors the down-block registration hierarchy with
`resnets.<index>.*`, optional `attentions.<index>.*`, and
`upsamplers.0.conv.*`. Each ResNet consumes exactly one residual sample in
skip-stack pop order. It concatenates hidden and skip channels, applies the
additive-time ResNet and optional cross-attention, then performs nearest
neighbor upsampling followed by the learned 3x3 convolution at the end of the
stage.

The constructor accepts the skip-channel width for each ResNet explicitly;
this avoids assuming that every stage has uniform skip widths. Forward
validation checks skip count, batch/spatial compatibility, channels, backend,
time embedding width, and cross-attention context width. As with the down
block, this increment supports transformer depth 1 and rejects unsupported
depths rather than silently degrading them.
