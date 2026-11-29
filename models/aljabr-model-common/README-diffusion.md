# Diffusion model integration

## Conditional 2D UNet adapter

`UNet2DConditionalInvoker` adapts the existing Aljabr
`UNet2DConditional` model to the generic diffusion execution contract.
It delegates checkpoint-specific conditioning extraction and sigma-to-time
conversion to `UNet2DConditioningMapper`.

The mapper receives the borrowed latent sample, request-owned prepared
conditioning, and current sigma-step context. It returns owned
`UNet2DModelInputs`: timestep embeddings and optional encoder hidden states.
The invoker closes these temporary tensors after the model call. The model
and prepared conditioning remain owned by their enclosing model/request
lifecycles.

This deliberately does not hard-code CLIP, T5, a tokenizer, a scheduler
parameterization, or a checkpoint's sigma-to-timestep policy in the generic
adapter. Those belong in checkpoint/family mapping implementations.

**Compatibility note:** the current `UNet2DConditional` implementation is
documented in its source as a simplified scaffold, not a complete
checkpoint-compatible Stable Diffusion UNet. This adapter establishes the
reusable invocation seam; it does not claim end-to-end checkpoint support.


## Arbitrary-depth conditional UNet topology

`UNet2DConditionalConfig` accepts an ordered list of `UNetStageConfig` values. Each entry defines the feature width at one resolution and optionally enables spatial attention by specifying a head count. The model creates one encoder stage and one decoder stage per entry, inserts learned stride-2 downsampling between encoder stages, and consumes skip tensors in reverse order while resizing decoder features to each skip's exact spatial dimensions.

The original seven-argument configuration constructor and standard two-stage defaults remain available. The current topology uses one residual/attention block per resolution; configurable residual-block counts, checkpoint-specific topology, and full Stable Diffusion/Flux checkpoint compatibility remain separate follow-up work.


## Per-stage residual depth

`UNetStageConfig` accepts a `residualBlocks` count in addition to channels and optional attention heads. The count controls encoder residual blocks at that resolution; the matching decoder creates one additional residual block to fuse the skip tensor. The two-argument stage constructor remains available and defaults to one encoder residual block. Attention, when enabled, is applied after each residual block in the stage. This is a generic composition policy; model-family adapters remain responsible for matching exact checkpoint block ordering and parameter naming.


## Configurable attention placement

UNetAttentionConfig separates attention placement from stage width and residual depth. The current supported policy can disable attention, apply SpatialTransformer after every residual block (the backward-compatible default when heads are supplied), or apply it only after the final residual block. Existing UNetStageConfig constructors remain source-compatible. This is an execution-placement policy only; alternate attention kernels and family-specific transformer variants remain separate implementations.
