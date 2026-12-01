# Stable Diffusion transformer configuration and checkpoint mapping

Aljabr separates reusable sequence computation from model-family checkpoint conventions.

## Architecture configuration

`StableDiffusionTransformerConfig` describes the sequential transformer stack:

- attention head count and per-head dimension
- encoder context dimension
- number of sequential transformer blocks

`SpatialTransformer` accepts this configuration while retaining its existing constructor overloads. Spatial channel normalization and 1x1 projections remain owned by `SpatialTransformer`; each sequence block is a registered `BasicTransformerBlock`.

This configuration is intentionally limited to the sequential attention family. Flux-style joint attention requires a separate block and configuration.

## Diffusers checkpoint mapping

`StableDiffusionTransformerCheckpointMapper` maps one Diffusers-style `BasicTransformerBlock` namespace into Aljabr state-dictionary names.

Example source namespace:

```text
down_blocks.1.attentions.0.transformer_blocks.0.
```

Representative bindings:

| Diffusers source suffix | Aljabr destination |
| --- | --- |
| `norm1.weight` | `norm1.weight` |
| `attn1.to_q.weight` | `attn1.query.weight` |
| `attn1.to_k.weight` | `attn1.key.weight` |
| `attn1.to_v.weight` | `attn1.value.weight` |
| `attn1.to_out.0.weight` | `attn1.output.weight` |
| `attn2.to_q/to_k/to_v.weight` | `attn2.query/key/value.weight` |
| `attn2.to_out.0.weight` | `attn2.output.weight` |
| `ff.net.0.proj.weight` | `ff_net_primary.projection.weight` |
| `ff.net.2.weight` | `ff_net_secondary.weight` |

The mapper validates all required names and source tensor shapes, ignores unrelated keys from the containing UNet checkpoint, and returns destination-keyed tensors. It does not decode Safetensors or PyTorch files; storage adapters own that work.

## Compatibility boundary

This is a transformer-block mapping increment, not a complete Stable Diffusion UNet checkpoint loader. Full compatibility still requires family-specific mapping for spatial projections, ResNet blocks, down/up samplers, time embeddings, model variants, and any differing attention/normalization policies. Validate against official checkpoints before claiming end-to-end parity.
