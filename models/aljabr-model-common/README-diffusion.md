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


## Pluggable UNet attention

UNet encoder, decoder, and bottleneck stages depend on the abstract
`UNetAttentionBlock` contract rather than directly constructing
`SpatialTransformer`. Supply an `UNetAttentionFactory` to a stage to
select an alternative backend- or model-family-specific implementation.
The factory-created attention module is registered as a child of its owning
stage, so normal module traversal, parameter collection, and lifecycle
management continue to work. The existing `SpatialTransformer` implements the contract directly and remains
the default; this preserves its module-tree and parameter paths. Existing
constructors retain that behavior.

Attention implementations borrow feature and context tensors and return
newly owned output tensors. The abstraction does not itself guarantee
Stable Diffusion, Flux, or other checkpoint compatibility: each family still
needs its own attention semantics, parameter layout, and weight mapping.


## Model-level attention provider selection

`UNet2DConditionalConfig` accepts an `UNetAttentionFactory` alongside the
stage topology. The same provider is used by each attention-enabled encoder,
decoder, and bottleneck stage; stages with attention disabled do not invoke
it. Existing constructors continue to select the default `SpatialTransformer`.
Use `withAttentionFactory(...)` to derive a configuration with a different
runtime provider without mutating the original configuration.

The factory is runtime construction policy, not checkpoint metadata. Family
adapters should select the provider when constructing the model, while
checkpoint-specific parameter mapping remains a separate responsibility.
## Independent bottleneck policy

UNetMidBlockConfig configures bottleneck residual depth and attention independently of the resolution stages. Its attention head count can be disabled with null or selected independently when divisible into the final stage's channel width. Existing UNet2DConditionalConfig constructors remain source-compatible and retain the historical default of one bottleneck residual block with the final stage's attention policy. This is a generic topology control, not a claim of exact Stable Diffusion or Flux bottleneck parity.


## Dimension-aware cross-attention

The NN module `CrossAttention` accepts independent query and context
embedding widths, projects both into a shared attention width, and projects
the result to an independently configured output width. It supports
batch-first sequence tensors, optional additive masks, and the backend's
causal-attention option. Inputs are borrowed; the returned output is newly
owned.

The diffusion `SpatialTransformer` now uses this primitive directly for
conditioning cross-attention. It no longer inserts an extra context-width
projection before the key/value projections. This keeps context-dimension
handling in the attention primitive and provides a reusable foundation for
family-specific parameter mapping. It does not yet establish exact
Stable Diffusion checkpoint parameter names or full UNet topology parity.


## Gated diffusion feed-forward network

The reusable NN module `GEGLU` implements the gated GELU projection used
by diffusion transformer feed-forward networks. It projects the final input
dimension to twice the hidden width, splits the result into value and gate
halves, applies GELU to the gate, and multiplies the two halves. Leading
batch/sequence dimensions are preserved.

`SpatialTransformer` now uses GEGLU for its feed-forward expansion before
the output projection. This replaces the previous plain Linear + SiLU
approximation and makes the feed-forward activation semantics closer to
common Stable Diffusion transformer blocks. The module's current parameter
names and complete block topology are not yet asserted to match a specific
checkpoint; exact mapping remains a separate family-adapter task.
