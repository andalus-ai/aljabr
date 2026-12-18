# CPU and Metal Storage Boundary Audit (2026-12-18)

## Scope

This audit follows the tensor lifecycle and ownership work in PRs #2249, #2252, and #2254. It checks whether CPU and Metal introduce independent `TensorStorage` owners that need the shared `TensorStorageContract`, or whether they consume and adapt storage owned elsewhere.

This is a source inspection of the current `main` tree. It is not a runtime validation or a claim that the relevant Gradle tests pass.

## Findings

### CPU backend

**CPU is a real `TensorStorage` allocation provider.**

- `CpuBackend.allocateStorage(long)` delegates to `allocateOutput(long)`.
- The output allocator is injectable through `TensorAllocator`; the default path delegates to the backend's CPU allocation path and produces host-accessible storage.
- `allocateOutput` validates that the allocator result implements `HostAccessibleStorage` and has sufficient capacity. On either validation failure it releases the allocation before throwing.
- `CpuTensorStorageAccess` is not an owner. It resolves the borrowed storage reference from a tensor and exposes its host segment to CPU kernels.
- `CpuTensorStorageContractTest` already applies the reusable `TensorStorageContract` to `CpuBackend.allocateStorage(64)`.

**Conclusion:** CPU's provider lifecycle is already covered by the shared contract. Avoid duplicating retain/release race tests in backend-specific suites. Keep provider-specific tests focused on allocator validation, allocation rollback, and CPU view/materialization behaviour.

### Metal tensor execution

**The current Metal tensor path is not a device-local `TensorStorage` provider.**

- `MetalTensorStorageAccess` is an access adapter. It requires `HostAccessibleStorage` and exposes a borrowed `MemorySegment`; it does not allocate, retain, or release storage.
- `MetalComputeBackend.allocateHostStorage` allocates host staging storage through the injected allocator (default: `CpuBuffer::new`). It rejects non-host-accessible or undersized allocations and releases rejected allocations.
- The implementation explicitly documents that device-local storage requires a separate Metal-native allocator and binding contract; opaque device storage is not currently passed through the FFM bridge.
- CPU fallback results are rewrapped by `MetalComputeBackend.wrap`. The new tensor adopts the fallback result's existing storage reference; it does not retain an additional reference. `MetalTensorStorageWrappingTest` verifies storage identity and exactly one final release.

**Conclusion:** There is no Metal `TensorStorage` provider to run through `TensorStorageContract` today. The relevant ownership boundary is host-staging allocation plus fallback-result handoff. Existing tests cover wrapping identity; allocator rejection/rollback and dispatch-output failure paths are the meaningful provider-specific targets.

### Metal KV cache

**Metal does own a separate native resource, but it is a KV-cache provider, not a tensor-storage provider.**

- `MetalKVCacheStorage` implements `KVCacheStorage` and `KVCacheBufferRegionProvider`, not `TensorStorage`.
- It allocates per-layer K/V Metal buffers, retains native Objective-C buffer handles, and releases partially allocated buffers if construction fails.
- Borrowed KV regions are exposed only through a callback-scoped arena. The callback receives a read-only contents view and a bounded native handle view.
- Active leases prevent mutation of visible prefixes and prevent close/clear operations that would invalidate borrowed data.
- `MetalKVCacheStorageTest` covers region access, read-only memory, direct attention, escaped-segment invalidation, borrowed-prefix protection, and close rejection while a lease is active. Hardware-dependent tests use assumptions and therefore may be skipped without a compatible Metal device.

**Conclusion:** Do not force this resource into the tensor storage contract. Keep KV-cache ownership and lease semantics in the KV-cache API, with its own provider contract and lifecycle tests.

### Safetensors adapter

The Safetensors implementation is a distinct `HostAccessibleStorage` owner backed by a retained shard-session lease. Its shared lifecycle contract is now covered by PR #2254. It is correctly separate from CPU and Metal access adapters.

## Boundary inventory

| Component | Owns `TensorStorage`? | Resource / responsibility | Shared tensor contract? |
|---|---:|---|---:|
| `CpuBackend.allocateStorage` | Yes | CPU host-accessible allocation | Yes; already applied |
| `CpuTensorStorageAccess` | No | Borrowed CPU kernel access | No |
| `MetalTensorStorageAccess` | No | Borrowed host-segment access for current FFM bridge | No |
| `MetalComputeBackend.allocateHostStorage` | Allocates via host allocator | Host staging allocation and validation | Provider's contract; no Metal-native provider yet |
| `MetalComputeBackend.wrap` | No new allocation | Transfers an existing storage reference to a wrapped tensor | Handoff-specific tests |
| `MetalKVCacheStorage` | No; implements KV-cache interfaces | Native Metal K/V buffers and callback leases | No; KV-cache-specific contract |
| `SafetensorTensorStorage` | Yes | Shard-session-backed mapped host storage | Yes; applied in PR #2254 |

## Recommended next work

1. Add focused tests for CPU output allocator rejection and undersized-allocation rollback if equivalent coverage is not already present in the current suite.
2. Add focused Metal host-staging allocator tests for non-host storage, undersized storage, and release-on-rejection; do not label these as device-local Metal storage tests.
3. Keep the existing Metal fallback wrapping test as the explicit ownership-transfer regression test. Consider an exception-path test if the constructor can fail after the fallback storage is obtained.
4. When a genuine device-local Metal tensor allocator/binding is introduced, give it its own `TensorStorage` implementation and apply the shared lifecycle contract at that point.
5. Keep `MetalKVCacheStorage` under its own lease/resource contract; do not conflate its native buffer lifecycle with tensor storage.

## Verification status

- Inspected current `main` source and test files listed above.
- Confirmed the shared CPU contract test exists in the current tree.
- Confirmed the Metal KV-cache tests include hardware-gated native resource and lease checks.
- No Gradle build or tests were run as part of this documentation audit.
