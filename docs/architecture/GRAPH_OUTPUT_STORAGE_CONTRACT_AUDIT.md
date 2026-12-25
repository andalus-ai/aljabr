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
| `CAST`, `TO` | `MAY_ALIAS_INPUT(0)` | Identity paths are possible; do not infer a fresh allocation from the operation name. |
| Arithmetic, activations, reductions, normalization, spatial, indexing and loss operations listed in the CPU switch | `FRESH_OUTPUT` only with `DISTINCT_LIVE_ALLOCATIONS`; otherwise `UNKNOWN` | Classification is conditional on the configured allocator and the operation's implementation. See the switch for the exact set; this is not a blanket guarantee for the operation family. |
| All other operations (including `ATTENTION`, `ROPE`, `CONTIGUOUS`) | `UNKNOWN` | No operation-level guarantee is asserted. |

### Allocator-dependent guarantees

The default unpooled CPU backend declares `DISTINCT_LIVE_ALLOCATIONS`. A pooled backend or injected allocator is conservative unless its allocator explicitly guarantees distinct live allocations. The backend checks the guarantee before reporting `FRESH_OUTPUT` for operations listed in its switch. This is an allocator contract, not proof that every kernel path uses that allocator.

When adding or changing a kernel, audit all successful paths (including zero-size, identity, dtype and layout branches) and ensure the result is allocated through the guaranteed allocator. If any path can alias or bypass it, downgrade the contract until that path is covered. Graph `OpType` and direct backend methods are not identical: `SIN` and `COS` are not graph enum constants.

### CPU / Metal contract matrix

| Operation category | CPU | Metal |
|---|---|---|
| Slice, transpose | `ALIASES_INPUT(0)` | `UNKNOWN` (CPU fallback) |
| Reshape, flatten, squeeze, unsqueeze | `MAY_ALIAS_INPUT(0)` | `UNKNOWN` (CPU fallback) |
| Cast, device transfer, dropout | `MAY_ALIAS_INPUT(0)` | `UNKNOWN` |
| Explicitly listed CPU allocating kernels | Conditional `FRESH_OUTPUT` | `UNKNOWN` (native or fallback) |
| Attention, RoPE, contiguous and unreviewed operations | `UNKNOWN` | `UNKNOWN` |

This matrix summarizes declared contracts, not native kernel coverage. Metal's fallback may preserve storage relationships, but the public Metal backend does not yet declare those relationships. The CPU switch remains the authoritative list for its conditional fresh-output cases.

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
