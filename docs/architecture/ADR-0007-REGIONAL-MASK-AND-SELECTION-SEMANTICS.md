# ADR-0007: Regional Mask and Tensor Selection Semantics

- Status: Proposed
- Date: 2026-12-13
- Scope: `aljabr-tensor`, diffusion mask consumers, compute backends, autograd

## Context

Regional image and latent editing needs two different operations:

1. Binary selection chooses one input value without interpolation.
2. Soft blending interpolates between two values using a continuous mask.

They are not interchangeable. A binary mask is a predicate; a soft mask is a weight field. Treating every mask as an arbitrary floating-point tensor makes it easy to accidentally accept values outside the binary domain or silently clamp a soft mask.

The current tensor dtype set has F32, F16, BF16, I32, I8, INT8, and block-quantized formats, but no BOOL dtype. `Tensor` and `ComputeBackend` do not currently expose `where` or `blend`. The operation graph has no corresponding operation kinds. Existing arithmetic and broadcasting implementations are not yet uniformly dtype-capable across providers. Therefore this decision deliberately defines semantics before adding public methods or claiming backend support.

## Decision

### 1. Keep binary selection and soft blending distinct

The intended high-level API is:

```java
Tensor selected = TensorOps.where(condition, edited, original);
Tensor blended = TensorOps.blend(alpha, edited, original);
```

These are target API shapes, not implemented APIs in this ADR.

- `where`: output element is `edited` when the condition is true, otherwise `original`.
- `blend`: output is `alpha * edited + (1 - alpha) * original`.
- The input tensors are never mutated.
- The output has the broadcasted shape of all operands.
- All operands must reside on a compatible device/backend. Cross-device movement is explicit, not implicit.
- Block-quantized inputs are unsupported initially unless a backend implements a mathematically correct dequantize/compute/requantize path.

### 2. Do not add BOOL dtype solely for regional masks

For the first implementation, binary conditions use I8 or INT8 storage with a strict value domain of exactly 0 and 1. Validation must reject all other values; it must not interpret arbitrary nonzero values as true.

This is a pragmatic bridge, not a declaration that integer tensors are a general replacement for boolean tensors. A first-class BOOL dtype should be considered separately when the broader tensor API needs logical operations, comparisons, predicates, and backend-wide storage support. Adding BOOL requires a complete dtype audit across allocation, casts, serialization, device transfer, indexing, views, and all backend providers; it must not be introduced as a local diffusion-only patch.

### 3. Define mask value and shape rules

Binary condition:
- Dtype: I8 or INT8.
- Valid values: exactly 0 or 1.
- No gradient is defined for the condition.
- Shape: broadcast-compatible with both value tensors.

Soft alpha:
- Dtype: F32, F16, or BF16.
- Valid values: finite and in the closed interval [0, 1].
- No implicit thresholding or clamping.
- Shape: broadcast-compatible with both value tensors.
- Gradients are supported with respect to alpha and both value tensors when the operation participates in autograd.

For both operations:
- The edited and original tensors must have the same floating-point dtype initially.
- Their shapes must be broadcast-compatible.
- The output dtype is the value-tensor dtype.
- F16/BF16 implementations accumulate the blend expression in F32 where the backend supports it, then convert once to the output dtype.
- Validation is based on logical tensor values and must honor strides and storage offsets.

### 4. Autograd contract

For `where(c, e, s)`:
- Gradient to `e` is incoming gradient where `c = 1`, zero elsewhere.
- Gradient to `s` is incoming gradient where `c = 0`, zero elsewhere.
- Gradient to `c` is undefined and must not be produced.
- Broadcasted gradients are reduced back to each input's original shape.

For `blend(a, e, s)`:

```
dE = G * a
dS = G * (1 - a)
dA = G * (E - S)
```

Each gradient is reduced across broadcast dimensions to the corresponding input shape. Mask tensors that do not require gradients simply do not receive a gradient.

The implementation must follow existing graph ownership and release conventions. It must not construct a chain of temporary public tensor operations whose intermediate lifetimes are ambiguous.

### 5. Backend and capability behavior

Add backend methods only as part of an implementation that also provides:
- explicit dtype and shape validation;
- arbitrary supported layouts or a documented materialization fallback;
- deterministic broadcasting semantics shared with existing tensor operations;
- explicit unsupported behavior for unsupported dtypes/devices;
- forward and autograd parity tests.

A backend must not advertise an operation merely because it can transfer the inputs to host and compute there. Host fallback, if introduced, must be explicit in the capability/dispatch contract and observable to callers.

The CPU backend is the reference implementation. Metal and other providers can add native kernels independently, but the public API must expose provider support rather than implying universal availability.

## Consequences

- No new tensor module is needed. The operation contract belongs to `aljabr-tensor`; diffusion modules remain responsible for preparing and aligning image/latent masks.
- No public `where` or `blend` method should be merged before the CPU implementation, autograd rules, and backend support behavior are tested.
- No BOOL dtype is added as part of this feature.
- The diffusion layer must preserve mask intent (binary versus soft) rather than infer it from pixel values after preprocessing.

## Implementation order

1. Add reusable validation for binary and soft mask operands, including broadcast shape calculation and logical-layout handling.
2. Implement CPU `blend` for F32, then F16/BF16 with F32 accumulation; add autograd and broadcast-gradient tests.
3. Implement CPU `where` for I8/INT8 conditions and floating value tensors; add autograd and broadcast-gradient tests.
4. Add Metal kernels and provider capability reporting.
5. Connect existing diffusion mask preparation to these operations; do not duplicate mask resampling or image conditioning.

## Non-goals

- Adding a general-purpose boolean algebra subsystem.
- Silently treating nonzero integer values as true.
- Clamping malformed soft masks.
- Implementing regional diffusion scheduling, agent orchestration, or model-specific denoising in the tensor module.
