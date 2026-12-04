# Reusable neural-network primitives

## Purpose

Model-family modules should own checkpoint naming, architecture configuration,
and model-specific composition. Common mathematical and tensor execution
components belong in `plugins/ml/aljabr-nn` so model implementations do not
duplicate attention, normalization, positional encoding, or other reusable
operations.

This document records the initial reusable transformer components and the
boundary expected for future additions.

## Transformer primitives

### `MultiHeadSelfAttention`

Package: `tech.kayys.aljabr.core.nn`

- Accepts packed token states with shape `[tokens, hiddenSize]`.
- Uses standard Q/K/V/output linear projection tensors.
- Supports arbitrary valid head counts and head dimensions whose product is
  the hidden size.
- Supports cumulative sequence boundaries, allowing ragged sequences or
  independent local windows to share one packed tensor without cross-sequence
  attention.
- Implements non-causal scaled dot-product attention.
- Owns its projection modules and their supplied parameter handles.

The component does not decide whether a model uses causal masking, RoPE,
relative positions, cross-attention, KV caching, or a model-specific attention
window policy. Those concerns should be explicit components or composition
policies rather than hidden defaults.

### `SinusoidalPositionEncoding`

Package: `tech.kayys.aljabr.core.nn`

- Generates a deterministic fixed sinusoidal table.
- Supports rank-two `[sequence, channels]` and rank-three
  `[batch, sequence, channels]` inputs.
- Broadcasts one position prefix across the batch dimension.
- Has no checkpoint parameters and does not own the input tensor.

Model modules may expose small adapters that translate checkpoint config or
model terminology into this shared primitive. The numerical implementation
must not be copied into each model family.

## Architecture ownership

- `aljabr-nn`: reusable tensor-level mathematical and neural-network
  components.
- Model modules: checkpoint mapping, architecture-specific hyperparameters,
  composition, model-specific masks/positions, and conformance fixtures.
- AQLI: inference lifecycle, scheduling, streaming transport, cancellation,
  and serving. It must not become a dependency of `aljabr-nn`.

## Extension rules

Before adding a model-local operation, check whether an existing NN primitive
already provides the required semantics. Extract a primitive only when at
least two plausible consumers exist or the operation is a broadly useful
mathematical building block.

Keep configurable behavior explicit. Do not make a generic primitive silently
assume one model's tensor layout, normalization epsilon, activation, causal
policy, or checkpoint naming. Prefer small composable components over a
universal transformer class with dozens of flags.

Every reusable component should have:
- documented input/output shapes and ownership semantics;
- backend-neutral tensor operations where possible;
- validation for dimensions, backend compatibility, and sequence boundaries;
- focused CPU correctness tests;
- separate backend parity tests before claiming accelerated support.
