# Foundation Contracts and Migration Plan

**Status:** Architecture policy and source-backed implementation plan  
**Baseline:** `main`, 2026-12-20  
**Scope:** Numerical foundation, linear algebra, tensor semantics, storage ownership, execution providers, extensions and adapters.

This document records the first implementation boundary for Aljabr's foundation consolidation. It is intentionally evidence-based: existing modules and contracts are reused; no replacement framework or speculative Gradle module is introduced here.

## 1. Existing foundation — preserve and consolidate

The repository already has distinct, independently consumable foundations:

| Existing Gradle project | Responsibility | Policy |
|---|---|---|
| `:plugins:ml:aljabr-numerics` | Scalar precision/tolerance, validation, deterministic random sources, stable accumulation/norms and shared special functions | Canonical scalar numerical semantics; keep dependency-light |
| `:plugins:ml:aljabr-linear-algebra` | Dense matrix/vector algorithms, factorizations, eigen/Schur methods, least-squares and iterative solvers | Reuse Numerics; do not duplicate tensor execution |
| `:plugins:ml:aljabr-tensor` | N-dimensional tensor semantics, storage, ownership, operations and backend interaction | Canonical tensor model; do not replace with Matrix/Vector |
| `:plugins:ml:aljabr-nn` | Reusable neural-network primitives | Build on Tensor |
| `:plugins:ml:aljabr-optim` | Optimizer algorithms and state | Build on Tensor/NN contracts |
| `:plugins:ml:aljabr-signal` | Optional spectral-analysis primitives | Keep optional; do not make it a mandatory numerical dependency |

The current direct Gradle dependency edges documented in `NUMERICAL_FOUNDATION_USAGE.md` should be refreshed from Gradle reports before any dependency migration. Do not infer project dependencies from package names or source imports alone.

## 2. Numerical semantics

The existing Numerics API already provides `NumericalPrecision`, `Tolerance`, `NumericalChecks`, `NonFinitePolicy`, `RandomSource`, `SplitMix64`, `CompensatedSum`, `StableNorm` and shared `SpecialFunctions`.

Preserve these contracts and strengthen them through tests and documentation rather than adding a second numerical-foundation module.

Rules:

- Tolerance is a comparison/convergence policy, not a dtype or arithmetic representation.
- Precision profiles must not silently determine tensor storage encoding.
- Non-finite handling is explicit at numerical boundaries; individual mathematical functions may define IEEE special-value behavior where documented.
- Deterministic random streams must document algorithm identity, seed behavior and split semantics. They are not cryptographic sources.
- Compensated summation improves rounding behavior but does not extend the representable range.
- Stable norms must define behavior when the mathematical result exceeds the representable range.
- Special-function accuracy claims must remain tied to reference data, domains, tests and measured evidence. A sampled maximum error is not a proven global bound.
- Keep pure-Java implementations usable without Vector API, FFM, native libraries or preview-JDK flags.

### Numerical contract gaps to investigate before API expansion

- Check all accumulation and reduction paths for consistent overflow/non-finite behavior.
- Specify whether accumulators are mutable single-operation objects and whether thread sharing is unsupported.
- Audit consistency of absolute/relative tolerance defaults across iterative solvers, decomposition rank decisions and public convergence APIs.
- Verify random-source splitting is deterministic and does not accidentally duplicate streams in parallel consumers.
- Keep algorithm-specific tolerances configurable; do not impose one global epsilon on all algorithms.

Do not add a generic `NumericContext`, `PrecisionManager` or global numerical policy object unless multiple real consumers demonstrate a shared requirement that the current small contracts cannot express.

## 3. Separate logical type, compute type and storage encoding

The tensor audit identifies a real modeling concern: the current tensor `DType` combines ordinary scalar types and block-quantized storage formats, while some ordinary scientific types (including F64 and I64) are not represented and I8/INT8 appear duplicated.

Do not solve this by merely adding enum constants or renaming values.

Before changing the public type model, specify and test these distinct concepts:

1. **Logical element type:** the values a tensor represents.
2. **Compute type:** the precision used for an operation and its accumulation.
3. **Storage encoding:** the physical primitive or packed/block representation.
4. **Quantization metadata:** scale, zero point, grouping, axis and encoding-specific parameters.

Preserve format-specific GGUF/Safetensors descriptors behind adapters until a canonical public contract and migration path are approved. Avoid breaking serialized formats or downstream model loaders.

## 4. Tensor and memory contracts

Preserve the existing provider-neutral `TensorStorage` contract and explicit retain/release ownership model.

- Tensor metadata describes logical values and layout; storage owns the allocation.
- Shape remains distinct from strides, storage offset and physical capacity.
- `Tensor.storage()` is borrowed unless explicitly documented otherwise; callers must not release a borrowed reference.
- A successful retain creates one ownership reference that must be balanced exactly once.
- Views retain shared storage and do not independently free the parent allocation.
- In-flight asynchronous work retains every resource it uses until actual provider completion.
- A host-accessible segment is valid only while the relevant storage ownership and arena scope remain alive; a retain does not imply thread-safe concurrent access.
- Device-only storage must remain valid without exposing a host pointer or `MemorySegment`.
- Copies, transfers and zero-copy boundaries must be explicit and observable.

Use existing storage, lifecycle, view and backend conformance fixtures. Extend them to uncovered providers instead of creating competing ownership frameworks.

## 5. Execution and kernel boundaries

Keep operation semantics independent of backend implementations.

- Public typed operations define mathematical behavior and validation.
- Kernel compatibility includes operation, dtype, shape, layout, precision, determinism, device and resource constraints where relevant.
- Capability inspection is not kernel selection; kernel selection is not scheduling.
- Fallback must preserve requested semantics and be diagnosable.
- A failed partially executed native operation must not be replayed blindly on another backend.
- Provider-native events/fences determine device completion before resource leases are released.

Do not create a universal plugin registry. Provider discovery may use explicit registration or Java `ServiceLoader` where useful.

## 6. Extension and adapter placement

Aljabr has two first-class optional capability categories:

- **Extension:** adds reusable computation on top of Aljabr public APIs and supported contracts.
- **Adapter:** connects Aljabr to an external library, runtime, format, storage system or representation.

Backend providers are implementations of Aljabr provider/backend contracts, not a third category. A backend may be distributed as an optional extension. Legacy package or artifact names containing `plugin` may remain during migration; they do not justify a new universal plugin architecture.

The BOM aligns versions only. Optional extensions/adapters remain opt-in and must not be pulled transitively by the foundational artifacts.

## 7. JDK and acceleration policy

The current repository's supported toolchain baseline is JDK 25. The JDK 28 readiness audit explicitly records that no preview/value-class migration is justified by current evidence.

- Do not change the supported baseline as part of numerical or memory consolidation without coordinated wrapper, plugin and CI validation.
- Keep FFM/native and Vector API implementations optional and isolated.
- Preserve pure-Java correctness/reference paths.
- Consider Valhalla value-object experiments only after the target toolchain is supported and JMH evidence demonstrates a meaningful benefit.
- Do not expose preview-dependent types in the stable public API.

## 8. Migration sequence

1. Refresh source-backed module/dependency inventory and verify Gradle project inclusion.
2. Add missing contract tests for existing Numerics and storage behavior.
3. Resolve logical/compute/storage type semantics before changing public dtype APIs.
4. Align tensor metadata, views and storage ownership across CPU and accelerator implementations.
5. Align operation semantics and kernel conformance across providers.
6. Remove duplicated legacy paths only after callers, tests and published compatibility are mapped.
7. Validate minimal dependency consumption and BOM alignment independently from optional providers.

Every implementation change must identify source paths, consumers, compatibility impact, tests and exact validation performed. Do not report a capability as implemented, validated or optimized solely because an interface or class exists.
