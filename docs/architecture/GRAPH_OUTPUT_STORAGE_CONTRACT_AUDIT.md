# Graph Output Storage Contract Audit

## Purpose

This document records the source-level evidence behind backend graph output-storage contracts. It complements graph liveness and alias analysis; it does not enable physical buffer reuse.

The contract describes the storage relationship of an operation result to its inputs. It is not a statement about whether an operation allocates in the common case, nor does it replace tensor retain/release ownership rules.

## CPU backend

The following classifications are implemented by `CpuBackend.outputStorageContract` and checked by `CpuOutputStorageContractTest` / `CpuGraphStorageAnalysisTest`.

| Graph operation | Contract | Source-level evidence and limits |
|---|---|---|
| `SLICE` | `ALIASES_INPUT(0)` | Builds a retained shape/layout view over input storage. Block-quantized CPU slices are currently rejected. |
| `TRANSPOSE` | `ALIASES_INPUT(0)` | Swaps logical dimensions/strides and retains input storage. Block-quantized CPU transpose is currently rejected. |
| `UNSQUEEZE` | `MAY_ALIAS_INPUT(0)` | Ordinary dtypes construct a shape view. Quantized inputs route through reshape, which may materialize. |
| `SQUEEZE` | `MAY_ALIAS_INPUT(0)` | Ordinary dtypes construct a shape view. Quantized inputs route through reshape, which may materialize. |
| `RESHAPE` | `MAY_ALIAS_INPUT(0)` | Can preserve existing storage/layout, but may materialize through `contiguous` when source layout cannot represent the requested shape. |
| `FLATTEN` | `MAY_ALIAS_INPUT(0)` | Returns a shape view for view-compatible strides; otherwise delegates to reshape and may materialize. |
| `DROPOUT` | `MAY_ALIAS_INPUT(0)` | Inference or zero-probability dropout returns the input handle. Active dropout allocates a result. Graph arguments are not yet mapped sufficiently to narrow this condition. |
| All other operations | `UNKNOWN` | No operation-level guarantee is asserted yet, even where current code appears to allocate a result. |

### Why arithmetic and native-looking operations remain UNKNOWN

A source path that calls an output allocator is not, by itself, a sufficient `FRESH_OUTPUT` guarantee. CPU permits an injected `TensorAllocator`, and the graph contract currently has no allocator lease/uniqueness contract proving that two simultaneously live results cannot receive overlapping backing storage. The analysis must not infer allocator behavior from the default allocator or operation name.

Promoting an operation to `FRESH_OUTPUT` requires evidence for every supported dtype/layout/path and a backend allocation contract guaranteeing storage independent of inputs and every other live backend output.

## Metal backend

Metal currently inherits the conservative default `ComputeBackend.outputStorageContract` (`UNKNOWN`). Keep that default.

Source inspection establishes several distinct execution paths:

- Native kernels allocate host-accessible staging output and transfer that storage reference into the resulting tensor.
- Explicit shape/view methods such as `slice` and `reshape` delegate to CPU fallback and wrap the returned storage.
- `wrap` adopts the fallback result's existing storage reference without retaining an additional reference; the wrapper is the owner that eventually releases it.
- `to` returns the same tensor for CPU/METAL targets, while other targets route through fallback. The graph argument representation is not yet used to prove which branch applies.
- Other methods can choose native or fallback execution based on dtype, shape, layout, runtime availability, and policy.

Existing ownership and view tests cover parts of these paths, but they do not constitute a complete graph-operation alias contract. Metal's native output staging is not proof of device-local allocation or of a globally unique allocation lease.

## Safety rules for future changes

1. Keep backend-independent graph analysis conservative.
2. A backend may report an alias only when every valid path covered by that contract aliases the specified input slot.
3. Use `MAY_ALIAS_INPUT` when a valid path can materialize and another valid path can alias.
4. Use `FRESH_OUTPUT` only after both operation semantics and allocator uniqueness are guaranteed for simultaneously live outputs.
5. Unknown, conditional, asynchronous, or backend-fallback paths must not be promoted based on their common case.
6. Buffer-reuse eligibility remains diagnostic until physical allocation, ownership transfer, alias closure, and asynchronous completion/fence semantics are accounted for.
7. Metal KV-cache buffers remain governed by their KV-cache lease contract; they are not ordinary graph tensor output storage.

## Verification

This is a source audit, not runtime validation. Existing relevant coverage includes:

- `CpuOutputStorageContractTest`
- `CpuGraphStorageAnalysisTest`
- `CpuTensorViewContractTest`
- `CpuDerivedViewStorageLifetimeTest`
- `MetalTensorViewBackendContractTest` (CPU-fallback logical view path, not native Metal view kernels)
- `MetalTensorStorageWrappingTest` (fallback storage handoff)
- `MetalComputeBackendOutputOwnershipTest` (staging-output release/transfer on dispatch paths)

No Gradle tests were run for this audit in the connector-only environment.
