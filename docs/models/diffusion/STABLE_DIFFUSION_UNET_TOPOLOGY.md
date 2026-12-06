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

The family topology is separate from the generic `UNet2DConditional` and is
not silently adapted to it. `StableDiffusionUNet2DConditionModel` now provides
the executable model-level orchestration boundary: it registers the injected
input/time/output modules and the family down/mid/up blocks under Diffusers
names, captures every down-path residual, consumes residuals in LIFO order,
and rejects unbalanced or structurally mismatched block compositions.

The composition deliberately accepts reusable modules rather than hiding
module construction in a god class. `StableDiffusionUNetFactory` now assembles
the input/output convolutions, output GroupNorm, and configured down/mid/up
blocks from the family config. The timestep MLP remains injected, as does the
attention implementation, so variants can share topology assembly without
coupling model construction to one attention backend. The current factory
explicitly requires 32 GroupNorm groups because the underlying ResNet blocks
currently implement that profile. The timestep argument is the sinusoidal
projection expected by the supplied MLP; the context argument is
already-prepared conditioning. This is not yet an end-to-end checkpoint-loading
or pipeline claim: a canonical timestep embedding implementation, complete
parameter-name/shape coverage, and numerical parity against Diffusers remain
separate validation work.

Only additive ResNet timestep injection is accepted in this profile because
that is the variant covered by the current ResNet mapper. Other model variants
must use explicit family configurations rather than silently falling back.


## First executable family block

`StableDiffusionDownBlock2D` now implements one Diffusers-style down stage
with exact child registration names:

- `resnets.<index>.*`
- `attentions.<index>.*` when cross-attention is enabled
- `downsamplers.0.conv.*` when downsampling is enabled

The block returns each post-ResNet (and post-attention) activation plus the
optional downsample activation as ordered residual samples. The caller keeps
these graph tensors alive and routes them to the corresponding up path.

Current execution boundary: additive-time ResNets, attention transformer depth
1, optional learned 3x3 stride-2 downsampling. Higher transformer depths and
scale/shift AdaGN are rejected rather than approximated. The family executor and factory now compose the matching mid/up blocks,
injected time embedding, input/output layers, and end-to-end skip-stack flow.


## Executable mid block

`StableDiffusionMidBlock2D` follows the Diffusers bottleneck ordering:
`resnets.0`, then each `attentions.<index>` followed by
`resnets.<index+1>`. It accepts an explicit count of attention/ResNet pairs,
the timestep embedding, and cross-attention context. Child registration uses
the family state-dictionary hierarchy rather than the generic scaffold's
legacy `resnet` / `attention` names.

The current executable profile is transformer depth 1 with additive-time
ResNet injection. The mid block validates NCHW channels, timestep embedding
width, context width, batch compatibility, and backend ownership. The
model-level composition connects the encoder skip stack, bottleneck, and
decoder while preserving the caller-provided time-embedding module.

## Timestep projection and embedding

The UNet accepts either an already projected timestep tensor through
`forward(sample, timestepProjection, context)`, or raw scheduler timestep
values through `forwardWithTimestepValues(..., timestepProjection)`.

`StableDiffusionSinusoidalTimestepProjection` implements the Diffusers
sinusoidal convention with configurable cosine-first ordering, frequency
shift, and maximum period. It performs timestep-dependent arithmetic using
tensor operations. Fixed frequency constants are prepared once per forward
call on the host and uploaded as a tensor; timestep values are not extracted
to host memory.

The CPU and Metal backends implement tensor sine and cosine. Metal dispatches
native elementwise kernels when `ALJABR_METAL_ENABLE_ELEMENTWISE_KERNELS=1`;
otherwise its configured fallback policy applies. Other backends must implement
the same `ComputeBackend.sin/cos` operations before using this projection;
unsupported backends fail explicitly rather than silently transferring device
data to the host. CUDA remains a separate backend implementation. The trainable MLP uses the checkpoint
names `time_embedding.linear_1.*` and `time_embedding.linear_2.*`.
