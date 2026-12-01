# Stable Diffusion UNet topology manifest

`StableDiffusionUNetConfig` and `StableDiffusionUNetTopology` define a
storage-independent, deterministic description of a Diffusers-style
conditional UNet. The topology manifest lists expected module paths and
channel dimensions for input/time embeddings, down blocks, middle block,
up blocks, and output layers.

## Canonical Stable Diffusion 1.x profile

The built-in `stableDiffusionV1()` profile describes:
- 4 latent input/output channels and 768-dimensional text context
- block channels 320, 640, 1280, 1280
- two ResNet layers per down block and three per up block
- cross-attention in the first three down blocks and last three up blocks
- a two-ResNet middle block with attention
- one transformer block per spatial transformer

The topology is an expected checkpoint manifest, not proof that
`UNet2DConditional` currently instantiates those exact modules. The generic
UNet execution scaffold has different stage composition and registration
names. A subsequent architecture increment must either introduce a dedicated
Stable Diffusion UNet implementation or refactor the generic graph to consume
an explicit block topology while preserving its current API.

The manifest intentionally does not decode Safetensors, own tensor memory,
select a compute backend, or introduce Flux joint attention.
