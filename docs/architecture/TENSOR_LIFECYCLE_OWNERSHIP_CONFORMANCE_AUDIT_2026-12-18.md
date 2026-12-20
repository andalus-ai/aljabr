# Tensor lifecycle and ownership conformance audit

**Audit date:** 2026-12-18  
**Repository:** `andalus-ai/aljabr`  
**Base:** current `main` at `1174a48232f6ec63572d1fff787c9426f0ee7543`  
**Scope:** `plugins/ml/aljabr-tensor` public tensor/storage contracts, eager tensor implementation, arena storage, host-accessible views, and existing shared test fixtures.  
**Validation:** static source and test inspection only. No Gradle task or runtime test was executed.

> This is a contract-to-evidence audit, not a defect report. Items labeled “verify” are targeted questions for executable validation; they are not asserted bugs.

## 1. Executive assessment

The current tensor module already has a comparatively explicit ownership model:
- `TensorStorage` exposes balanced `retain()` / `release()` ownership references.
- `Tensor.storage()` and `DefaultTensor.storage()` document the returned storage as borrowed.
- `DefaultTensor` takes ownership of one existing storage reference only after successful construction.
- `DefaultTensor.release()` is guarded by an atomic one-time release flag and releases the tensor-owned gradient and storage.
- `TensorOwnership.retain()` creates an independently closeable eager tensor handle over retained storage.
- `HostAccessibleStorageView` retains its parent and releases that parent on its own final release.
- Reusable storage and tensor-view contract fixtures exist, including retain/final-release races and sibling/nested views.

This is a strong base. The next work should close specific contract/evidence gaps rather than introduce another ownership abstraction.

## 2. Contract map

| Contract | Current owner | Existing evidence | Audit result |
|---|---|---|---|
| Storage reference balance | `TensorStorage` | `TensorStorageContract` | Shared fixture covers balanced retain/release and use-after-final-release |
| Atomic retain vs final release | Provider storage implementation | `TensorStorageContract.retainRacingWithFinalReleaseNeverResurrectsStorage` | Race fixture exists; run it against every provider implementation |
| Tensor owns one storage reference | `DefaultTensor` | `DefaultTensorTest` | Constructor success/failure ownership cases are present |
| Borrowed storage access | `Tensor.storage()` | API documentation and tests | Documentation is explicit; concurrent borrow-vs-close semantics need a clear supported-use statement |
| Independent retained tensor handle | `TensorOwnership` | Source implementation | Add direct contract tests for values, metadata, independent release, constructor failure and source-close races |
| Parent-owned storage view | `HostAccessibleStorageView` | `HostAccessibleStorageViewTest` | Parent retention, nested/sibling lifetime, range validation and final invalidation are covered |
| Tensor slice/view ownership | Tensor implementation/backend | `TensorViewContract` | Covers slice, strided reductions, contiguous copy, sibling views and transpose |
| Tensor close idempotence | `DefaultTensor` | Existing lifecycle assertions and tensor tests | Confirm assertions exercise all resource-owning implementations, not only default eager tensors |
| Lazy materialization ownership | Lazy tensor implementation | Graph lease and lazy lifecycle tests | Existing focused tests; separately audit wrapper/result ownership and concurrent eval/release |
| Device/native provider lifetime | Provider storage | Shared contract fixture available | Need to identify every implementation and ensure it runs the shared contract |

## 3. Important implementation details confirmed

### 3.1 Storage contract

`TensorStorage` defines capacity and ownership only; it deliberately does not require heap, host address, FFM segment, or device-local representation. A successful `retain()` creates one additional reference that must be balanced by one `release()`.

This is the right provider-neutral abstraction. Do not add arena, pointer, or database concepts to this interface.

### 3.2 Eager tensor ownership transfer

`DefaultTensor` documents that successful construction takes one existing storage reference. If validation/construction fails, ownership remains with the caller. The implementation validates shape/layout and storage capacity before the object becomes usable.

This rule needs to remain consistent across every constructor and factory. In particular, factory methods that allocate storage must close/release it if tensor construction fails.

### 3.3 Borrowed storage

`DefaultTensor.storage()` checks that the tensor handle is open and returns the storage without retaining it. Callers must retain explicitly if they need storage to outlive the tensor.

The contract should distinguish:
- a borrowed Java reference to the storage object;
- an ownership reference counted by the storage implementation;
- a raw host `MemorySegment` obtained from host-accessible storage.

The latter is not automatically protected by a retained storage reference after the caller releases that reference. Documentation and examples should not imply that a raw segment remains valid indefinitely.

### 3.4 Host-accessible views

`HostAccessibleStorageView.view(...)` checks non-negative offset/length, overflow-safe end calculation, and parent capacity before retaining the parent. If segment slicing fails after retain, it releases the parent before propagating the failure.

The view has its own reference count and releases its retained parent only on final view release. Existing tests cover nested and sibling view lifetime.

### 3.5 Tensor handle release

`DefaultTensor.release()` uses an `AtomicBoolean` to ensure the handle's owned resources are released once. It detaches the owned gradient under synchronization and attempts to release both gradient and storage, preserving secondary failures as suppressed exceptions.

This is a useful exception-safety pattern. Keep it covered by tests where both child-gradient release and storage release fail, to ensure the failure aggregation contract remains intentional.

## 4. Coverage already present

The following tests/fixtures exist in the audited source tree:

- `TensorStorageOwnershipContractTest`
- `TensorStorageContract` reusable provider fixture
- `HostAccessibleStorageViewTest`
- `TensorViewContract` reusable provider fixture
- `DefaultTensorTest`
- `TensorLifecycleAssertionsTest`
- `GraphMaterializationLeaseTest`
- `LazyTensorGraphLeaseIntegrationTest`
- `LazyTensorLifecycleConcurrencyTest`
- `LazyTensorReleaseTest`
- `AttentionFusionMaterializationLifecycleTest`

The shared storage fixture currently verifies:
1. balanced retain/release;
2. multiple retains require matching releases;
3. final release rejects further access and ownership operations;
4. retain racing with final release does not resurrect storage;
5. host-accessible segment scope is invalidated after final release.

The shared view fixture currently verifies:
1. slice metadata and independent storage ownership;
2. reductions read logical elements from strided views;
3. contiguous materialization allocates independent storage;
4. sibling views retain storage independently;
5. transpose preserves strides, offset, and independent ownership.

These are meaningful tests. The key follow-up is to ensure the fixtures are applied to all relevant implementations/providers and actually run in CI.

## 5. Gaps to verify and recommended additions

### P0 — Verify every storage implementation against the shared contract

Inventory all concrete implementations of `TensorStorage` across the repository, including CPU, Metal, CUDA, native, mapped, pooled and test implementations.

For each implementation record:
- owner module and build profile;
- whether it is included by default;
- whether `TensorStorageContract` is applied;
- whether host accessibility is supported;
- how final release reclaims the underlying allocation;
- whether retain/final-release is race-safe;
- whether failed allocation/initialization cleans up partial resources.

Do not infer conformance from implementing the interface.

### P0 — Direct tests for `TensorOwnership.retain()`

Add focused tests for:
- retained handle preserves shape, dtype, device, backend and layout;
- retained handle shares the exact storage without copying;
- releasing the source first leaves the retained handle usable;
- releasing the retained handle first leaves the source usable;
- both handles release exactly one reference;
- source already released is rejected;
- constructor failure after retain balances the added reference;
- lazy/non-storage-exposing tensors fail clearly without leaking a materialized resource;
- concurrent source release and retain operation have a documented, deterministic contract.

The concurrency case deserves special care: `storage()` returns a borrowed reference. A sequence that obtains the borrowed storage and then retains it is only safe while the source tensor is guaranteed live. Decide whether callers must externally synchronize this sequence or whether a new atomic tensor-level retain operation is required. Do not add such an API until a real concurrency requirement is established.

### P0 — Clarify borrowed segment lifetime

For `HostAccessibleStorage.segment()` and any equivalent provider method, document the required lifetime discipline:
- which storage reference keeps the segment valid;
- whether use is permitted concurrently with final release;
- whether callers need to retain storage for the entire segment-use interval;
- whether provider operations may invalidate/reallocate the segment;
- whether access is synchronized or caller-coordinated.

A retained storage reference protects lifetime; it does not necessarily make concurrent writes safe.

### P1 — Constructor/factory exception safety

Audit every allocation-to-tensor path:
- allocate storage;
- initialize storage;
- construct tensor;
- transfer ownership;
- clean up on every failure path.

Add failure-injection tests for initialization and constructor validation. Verify no reference leak and no double release. In particular, test factory paths that allocate before validating shape/dtype/layout.

### P1 — Close idempotence and failure aggregation

Test:
- repeated tensor `release()/close()` calls;
- storage released exactly once;
- owned gradient released exactly once;
- storage release still attempted if gradient release fails;
- primary and suppressed exceptions are preserved;
- methods requiring live storage reject access after close;
- immutable metadata access after close is explicitly specified.

### P1 — View bounds and aliasing

Extend shared view tests for:
- zero-length views;
- empty dimensions;
- offset and length at exact capacity boundary;
- arithmetic overflow;
- nested views at non-zero parent offsets;
- read/write alias visibility;
- read-only or immutable storage if supported;
- concurrent view retain/release;
- backend operations on unsupported layouts fail explicitly or materialize correctly.

### P1 — Lazy tensor materialization lifecycle

Keep lazy graph/materialization ownership separate from eager storage ownership. Validate:
- repeated `eval()` returns the documented borrowed/owned result semantics;
- wrapper close releases only resources it owns;
- graph lease keeps required materialized storage alive;
- cancellation and failure release temporary results;
- concurrent eval/release has a defined outcome;
- fused graph nodes do not retain dead input handles or release shared materializations too early.

### P2 — Provider lifecycle integration

Apply the reusable contracts to each provider's storage and view implementations. Add provider-specific tests for asynchronous completion, device synchronization, native handle release, allocator pools and device loss where applicable.

Do not require a device backend to expose host segments merely to pass a host-specific test. The generic storage contract must remain backend-neutral.

## 6. Recommended API/documentation decisions

1. Keep `TensorStorage` as the provider-neutral ownership contract.
2. Keep `HostAccessibleStorage` as an optional capability; do not make host access mandatory.
3. Keep `Tensor.storage()` borrowed and explicit.
4. Keep `TensorOwnership.retain()` as an eager storage-sharing operation; document its source-liveness precondition.
5. Do not make `Tensor` itself a value object: it has identity, mutable lifecycle state, autograd state and resource ownership.
6. Do not expose raw native handles or arena ownership through the generic tensor API.
7. Keep lazy materialization leases distinct from storage reference counting; they solve related but different ownership problems.
8. Prefer reusable provider conformance fixtures over duplicated test logic.

## 7. Proposed acceptance gates

Before marking tensor lifecycle/ownership as validated:

- [ ] Every concrete storage implementation is inventoried.
- [ ] Every supported provider runs the generic storage contract.
- [ ] Every host-accessible provider has segment invalidation/lifetime tests.
- [ ] Every tensor factory has exception-safe allocation transfer.
- [ ] Retained tensor handles have direct tests.
- [ ] Slice/view/transpose ownership tests pass for each applicable backend.
- [ ] Lazy materialization and cancellation lifecycle tests pass.
- [ ] Close/release idempotence and failure aggregation are covered.
- [ ] Build/test results are recorded for default and optional provider profiles.
- [ ] No API claims stronger guarantees than the tests and provider contract establish.

## 8. Next implementation sequence

1. Add a concrete-storage implementation inventory with provider and build-profile ownership.
2. Add direct `TensorOwnership.retain()` contract tests, including reference-count and failure-path assertions.
3. Add factory exception-safety tests using a storage allocator that can fail at controlled stages.
4. Clarify the borrowed segment and concurrent close contract in public Javadocs.
5. Run the shared fixtures against every applicable provider in supported CI.
6. Fix only verified defects; avoid broad ownership API redesign.
7. Move to autograd module ownership only after this tensor contract is stable.

## 9. Non-goals

- No new universal lease/handle abstraction.
- No change to `TensorStorage` ownership semantics without a demonstrated provider requirement.
- No assumption that all device storage is host accessible.
- No claim of thread-safe tensor value mutation merely because retain/release is thread-safe.
- No claim that the current tests pass; this audit did not execute them.
- No conversion of resource-owning tensors, buffers, arenas or native handles into Valhalla value objects.

## 10. Source files inspected

- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/memory/TensorStorage.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/memory/ArenaTensorStorage.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/memory/HostAccessibleStorageView.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/memory/ArenaTensorAllocator.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/memory/Buffer.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/Tensor.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/TensorOwnership.java`
- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/DefaultTensor.java`
- `plugins/ml/aljabr-tensor/src/test/java/tech/kayys/aljabr/core/memory/TensorStorageOwnershipContractTest.java`
- `plugins/ml/aljabr-tensor/src/test/java/tech/kayys/aljabr/core/memory/HostAccessibleStorageViewTest.java`
- `plugins/ml/aljabr-tensor/src/test/java/tech/kayys/aljabr/core/tensor/DefaultTensorTest.java`
- `plugins/ml/aljabr-tensor/src/testFixtures/java/tech/kayys/aljabr/testing/TensorStorageContract.java`
- `plugins/ml/aljabr-tensor/src/testFixtures/java/tech/kayys/aljabr/testing/TensorViewContract.java`
