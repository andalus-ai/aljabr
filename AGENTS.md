# AGENTS.md — Aljabr contributor guidance

## Product vision and scope

Aljabr is the reusable, Java-native computational foundation for mathematical, numerical, statistical, scientific-computing, and machine-learning workloads. It should provide a coherent public programming model and computational semantics, with multiple interchangeable execution providers.

The architectural principle is:

> One Aljabr programming model. One set of computational semantics. Multiple interchangeable execution providers. Independently extensible capabilities. From laptop to distributed infrastructure.

Aljabr owns:
- Public Java APIs and the developer-facing programming model.
- Computational semantics: data types, shapes, broadcasting, precision, determinism, memory/resource behavior, concurrency, and errors.
- Capability identity, metadata, registry contracts, and provider compatibility/selection mechanisms. Aljabr evaluates capabilities and initializes providers; the consuming application/runtime owns product-specific selection policy.
- Provider and extension SPIs, compatibility rules, validation, and conformance contracts.
- Reusable mathematical, numerical, statistical, scientific, ML, and deep-learning primitives.

Keep these boundaries explicit:
- **AQLI** owns inference serving: model serving, request scheduling, runtime lifecycle, deployment, and serving orchestration. Aljabr supplies reusable computation and model-execution primitives; it is not the serving control plane.
- **Tafkir** owns training workflows, fine-tuning orchestration, dataset pipelines, and training lifecycle. Aljabr owns reusable algorithms, tensors, optimizers, and computational primitives. Do not introduce a Tafkir dependency into Aljabr.
- **Farabi** owns research and analytics workflows: data import, research questions, analysis planning, method selection, governance, interpretation, BI, and reporting. Farabi may consume Aljabr's mathematical/statistical/ML capabilities without moving research workflow responsibilities into Aljabr.
- Visualization and presentation belong in the appropriate presentation products (such as Tenun/Batik), not in Aljabr's numerical core.
- Aljabr must remain independently useful outside the Andalus ecosystem.

Do not turn Aljabr into a mandatory all-in-one runtime. Keep the foundational core small; domain modules independently consumable; execution providers optional; and convenience bundles opt-in. A statistics-only application must not require deep-learning, GPU, native, distributed, CDI, or serving infrastructure.

## Extension and adapter model

Aljabr recognizes only two first-class categories for optional ecosystem capabilities:

- **Extension:** adds reusable computational capability on top of Aljabr's public APIs and supported contracts.
- **Adapter:** connects Aljabr to an external library, runtime, format, storage system, or data representation.

Do not introduce a separate first-class plugin architecture. The word "plugin" may remain in legacy package, artifact, or migration names while those implementations are being ported; it does not authorize a new universal plugin registry, lifecycle, marketplace, dependency-injection framework, or plugin-specific public API.

Backend providers are implementations of Aljabr's provider/backend contracts. They are not a third extension category. A backend implementation may be distributed as an optional extension. Use Java `ServiceLoader` or explicit registration only where provider discovery is useful; discovery is an implementation mechanism, not a separate product concept.

Placement rules:
- Keep broadly reusable mathematical, numerical, tensor, memory, and execution semantics in the canonical Aljabr foundation.
- Keep optional but reusable computational capabilities as extensions. Small cohesive capabilities may remain modules in this repository; use a separate repository only when independent lifecycle, ownership, dependency, or specialization justifies it.
- Use adapters for boundary translation and interoperability. Adapters must not establish competing tensor, dtype, shape, memory-ownership, or execution semantics.
- Keep domain-specific workflows, model-specific specializations, and application capabilities outside the foundational repository unless they are broadly reusable primitives.
- Do not split a module or repository merely because it can be split. Prefer cohesive ownership and a unified release/BOM experience over excessive fragmentation.

Every extension and adapter must consume documented public APIs or supported SPIs. Internal implementation classes are not extension contracts. The Aljabr BOM aligns versions but must not pull optional capabilities transitively. Minimal consumers must remain able to select only the modules they need.

## Architecture and dependency principles

- Keep one stable public Aljabr API independent of implementation libraries and execution providers.
- Third-party libraries (for example, numerical, linear-algebra, or ML libraries) may be used behind internal adapters. Never leak their types, annotations, exceptions, or lifecycle assumptions into Aljabr's public API.
- Prefer pure Java reference implementations for portability and as correctness oracles. Native libraries, Java Vector API, FFM integrations, GPU runtimes, and distributed execution are optional providers or modules, not mandatory core dependencies.

- Treat zero-copy as a precise data-movement and ownership contract, not a synonym for off-heap or persistent storage. Document copies at every API/native/storage boundary; distinguish Java-heap-copy avoidance from end-to-end zero-copy.
- Keep memory lifetime, allocation ownership, borrowing/aliasing, synchronization and reclamation semantics independent of a particular key-value database. A returned segment must never outlive its owning allocation, and compaction/reallocation must not invalidate outstanding views without an explicit lease or equivalent guarantee.
- Durable key-value engines are optional storage adapters. They must not be the default memory manager, tensor allocator, model cache or inference KV-cache policy. Do not silently select a database when no provider is configured.
- Keep ephemeral off-heap stores distinct from persistent databases in module names, documentation and diagnostics. The canonical provider module is `aljabr-offheap` (opt in with `-PwithOffHeapStore=true`); the old `aljabr-helixdb` module is a deprecated compatibility adapter. Never describe an in-process arena-backed map as a database or as persistent.

- Keep incubating/preview JDK APIs isolated in optional modules. Do not make core consumers adopt preview flags or a newer JDK solely to use an optional accelerator.
- Treat FFM as an optional native interoperability mechanism. Do not make JNI or any native runtime a default requirement; retain compatibility paths only where justified and documented.
- Preserve modular Gradle consumption. A BOM aligns versions; it must not pull every module transitively. Curated bundles/starters are optional convenience layers.
- Avoid circular dependencies. Domain APIs depend on stable lower-level contracts; provider implementations depend on the relevant SPI and API, never the reverse.
- Introduce domain-specific SPIs only when the corresponding capability contract is sufficiently understood. Do not create speculative SPI modules for every future domain.
- Prefer Java `ServiceLoader` and explicit registration for provider discovery. Avoid mandatory heavyweight plugin frameworks, automatic executable-extension downloads, and reflection-heavy discovery in minimal deployments.
- External providers must be publishable and usable from repositories outside Aljabr through documented, versioned Aljabr APIs/SPIs.
- Do not assume an external provider is trusted. Define clear ownership and cleanup for resources, classloaders, initialization failures, and shutdown. Use process isolation for untrusted or operationally isolated providers where appropriate; do not claim in-process plugin loading is a security sandbox.
- Keep provider selection explainable. Never silently violate requested precision, determinism, device, compatibility, or resource constraints during fallback.
- Distributed execution is an optional execution model. Aljabr owns computational and execution contracts, not the cluster scheduler or cloud control plane.

## Provider and capability contracts

Provider metadata and capability metadata are related but distinct. Keep the following states distinct; do not collapse them into one boolean or one provider-supplied stability label:
- **Declared:** a provider claims to implement a capability.
- **Installed:** the provider artifact is present.
- **Available:** required runtime resources are currently available.
- **Compatible:** provider/API/capability versions and constraints match.
- **Validated:** the implementation passed the applicable conformance checks.
- **Stable:** the capability has an Aljabr-defined maturity designation.
- **Optimized:** representative benchmarks demonstrate an optimization under documented conditions.

A provider's declaration or self-reported maturity is not proof of compatibility, correctness, or performance. Capability descriptors should express relevant constraints such as operation, dtype, shape, device, precision, determinism, memory, and distribution support where applicable.

Provider lifecycle must fail clearly and clean up partially initialized resources. Explicit provider selection should be possible for reproducibility and diagnostics. Automatic selection must expose enough diagnostics to explain the selected provider and rejected alternatives.

## Ultimate implementation roadmap

Treat this roadmap as the shared architectural direction. It is a sequence of dependency-aware phases, not a requirement to finish every phase before any later work can start.

### Phase 0 — Source-of-truth repository audit

- Maintain `docs/architecture/SDK_VISION_ALIGNMENT_AUDIT.md` as the current targeted audit of SDK vision alignment, evidence-backed gaps and the next lifecycle/ownership conformance increment. Refresh it when module paths, public contracts or build inclusion materially change.

- Inventory actual Gradle projects/modules, source sets, public APIs, implementations, tests, dependencies, and build conventions.
- Map existing tensors, arrays, operators, numerical kernels, model abstractions, execution backends, provider and legacy-plugin mechanisms, and native integrations.
- Identify duplicate abstractions, circular dependencies, API leaks, compatibility constraints, incomplete implementations, and missing tests.
- Produce an evidence-based module map, dependency graph, gap analysis, and prioritized migration backlog.
- Inspect the repository before adopting proposed module names or creating new module boundaries. Architecture sketches are targets, not evidence that a module already exists or is needed.

### Phase 1 — Minimal core provider SPI

- Establish provider identity, descriptor metadata, API compatibility declarations, capability declarations, provider context/configuration, lifecycle, and well-defined failure behavior.
- Keep the base SPI small and independent of domain-specific implementation libraries and optional runtime frameworks.
- Support both Java `ServiceLoader` discovery and explicit registration.
- Review and evolve existing provider-SPI work rather than creating competing contracts.
- Do not put inference-serving, training orchestration, CDI, Mutiny, logging implementations, or accelerator SDKs in the base SPI.

### Phase 2 — Capability registry and conformance

- Define stable capability identifiers, metadata/versioning, compatibility evaluation, registration/discovery, and diagnostic reporting.
- Implement registry lifecycle and capability state transitions using the Phase 1 contracts.
- Build reusable provider SPI tests and capability-specific conformance suites.
- Establish independent numerical references and correctness tests; a provider's self-test alone is insufficient evidence.
- Separate correctness conformance from maturity and performance benchmarking.
- Ensure an external repository can implement, register, inspect, and validate a provider using published contracts.

### Phase 3 — Public API and computational semantics

- Define the public Java programming model for core numerical values, arrays/tensors, vectors/matrices, operations, and execution contexts.
- Specify dtype promotion, shape rules, broadcasting, indexing, precision, overflow, NaN/infinity behavior, determinism, random-number semantics, memory ownership, concurrency, cancellation, and error behavior.
- Keep semantics independent of the selected provider. Provider-specific limitations must be explicit and inspectable.
- Provide stable API contracts and tests before broad domain API expansion.
- Coordinate capability identifiers and constraints with Phase 2; do not let registry metadata invent or redefine computational semantics.

### Phase 4 — Reference and baseline providers

- Implement a portable pure Java reference provider as a correctness baseline.
- Build baseline CPU numerical and linear-algebra functionality on the agreed public API and SPI.
- Reuse existing implementations where they meet the contracts; avoid unnecessary rewrites.
- Demonstrate end-to-end discovery/registration, capability inspection, execution, diagnostics, and conformance.
- Establish deterministic fixtures and representative correctness tests before optimization.

### Phase 5 — Accelerated execution providers

- Add optional CPU parallelism and Java Vector API implementations where supported by the project's JDK policy.
- Add optional FFM/native and BLAS/LAPACK adapters behind Aljabr contracts.
- Evaluate GPU providers (including CUDA or other accelerators) as independent optional integrations.
- Implement explainable provider selection, explicit overrides, compatibility checks, safe fallback, and resource management.
- Benchmark only after correctness conformance. Document exact JDK, device, shape, dtype, precision, warmup, and measurement conditions.

### Phase 6 — Mathematical, statistical, and scientific expansion

- Expand reusable math, linear algebra, sparse operations, probability, distributions, descriptive and inferential statistics, regression, Bayesian methods, optimization, integration, interpolation, ODEs, simulation, signal processing, and time series.
- Build domain algorithms on shared foundational semantics rather than creating incompatible parallel data models.
- Keep modules independently consumable; do not make statistical consumers depend on ML/DL or accelerator stacks.

### Phase 7 — ML, deep learning, and NLP foundations

- Add classical ML estimators, preprocessing, feature engineering, pipelines, evaluation, classification, regression, clustering, and dimensionality reduction.
- Add autograd, computational graphs, neural-network primitives, losses, optimizers, and model-execution primitives as their foundational tensor contracts mature.
- Add reusable NLP foundations such as tokenization, embeddings, and text/vector operations where they fit Aljabr's computational scope.
- Keep model serving in AQLI and training workflow/orchestration in Tafkir.

### Phase 8 — Distributed execution

- Define partitioning, data locality, serialization, remote execution, aggregation/reduction, retries, fault handling, cancellation, resource limits, and deterministic distributed random/reduction semantics.
- Express whether each capability is distributable and under which constraints; do not imply every algorithm can run on a cluster.
- Keep cluster scheduling, deployment, and cloud control planes outside Aljabr.
- Preserve the same public computational model where feasible, while making distributed behavior and limitations explicit.

### Phase 9 — Developer ecosystem and product integration

- Provide a version-aligned BOM, optional curated bundles/starters, CLI diagnostics, JBang workflows, and notebook/Jupyter integration where practical.
- Keep the same Aljabr API across application, CLI, and notebook usage; do not create a separate notebook-only programming model.
- Publish extension-author documentation, compatibility policy, conformance kits, examples, and provider diagnostics.
- Integrate with AQLI, Tafkir, and Farabi through stable APIs without transferring their product responsibilities into Aljabr.

## Parallel execution strategy and dependency gates

Parallelize work where contracts allow it. Do not enforce a strictly serial phase-by-phase process, and do not let parallel work independently invent conflicting interfaces.

Recommended work waves:

1. **Foundation:** run the Phase 0 repository audit and Phase 1 SPI work concurrently.
2. **Contract design:** develop Phase 2 registry/conformance design and Phase 3 computational-semantics/public-API design concurrently. Review capability metadata against the evolving provider SPI and semantics.
3. **Implementation preparation:** scaffold Phase 4 provider work and Phase 2 conformance fixtures in parallel. Final provider implementation must use stable SPI and public API contracts.
4. **Execution and domain planning:** research/prototype Phase 5 accelerators and design Phase 6 domain capabilities while Phase 4 establishes a working reference implementation. Do not make accelerated providers the correctness baseline.
5. **Expansion:** develop Phase 6 and Phase 7 domain modules in parallel only where their shared foundations and module contracts are stable. Phase 8 distributed design can begin earlier, but production implementation depends on stable execution and data semantics.
6. **Ecosystem:** documentation, BOM design, CLI planning, extension examples, and downstream integration planning can proceed incrementally; finalize them against published APIs and actual module boundaries.

Use these dependency gates:

- **SPI gate:** provider identity, lifecycle, compatibility, and capability-declaration contracts are reviewed and stable before dependent implementations are treated as final.
- **Semantics gate:** public types, numerical behavior, precision, shape, memory, and execution contracts are documented and tested before broad provider/domain implementations depend on them.
- **Conformance gate:** shared provider tests and capability-specific correctness criteria exist before a provider is described as validated.
- **Reference-provider gate:** at least one end-to-end pure Java provider demonstrates registration/discovery, execution, diagnostics, and conformance before accelerated providers become the primary implementation path.
- **Interoperability gate:** an independently developed provider can implement the published SPI without changing consumer-facing APIs or depending on Aljabr internals.
- **Distributed gate:** distribution constraints, data semantics, failure behavior, and deterministic reduction/RNG expectations are explicit before claiming a capability is distributed.

Design, repository audits, compatibility research, test-fixture preparation, documentation drafts, and isolated prototypes may begin before a gate is complete. Do not merge dependent production implementations that encode provisional contracts without clearly marking and isolating the experiment.

For parallel PRs:
- Keep each PR focused on one contract, module, provider, or roadmap deliverable.
- State upstream dependencies and the gate each PR satisfies.
- Avoid simultaneous incompatible edits to shared API/SPI files; nominate one owner/reviewer for cross-cutting contracts.
- Prefer additive, reviewable changes and explicit migration notes over broad rewrites.
- Rebase or reconcile against current repository state without discarding other contributors' work.

## Execution architecture and multi-team delegation

This section operationalizes the roadmap's parallel-execution strategy for work on memory, backend execution, graph planning and runtime integration. It is a coordination guide, not a mandate to create all proposed abstractions or modules.

### Workstreams that may start in parallel

Run these as independent audits first. Each team must inspect current source, callers, tests and build wiring before proposing changes.

| Workstream | Primary ownership | Audit scope | Initial output |
|---|---|---|---|
| A. Execution runtime | Runtime team | Compute-runtime lifecycle, provider discovery, backend selection, sessions, initialization/shutdown and the Aljabr/AQLI boundary | Runtime flow and ownership map; lifecycle gaps; minimal integration proposal |
| B. Backend contracts and dispatch | Backend team | `ComputeBackend`, `aljabr-spi-compute`, CPU backend, capability declarations, operation support, dispatch and fallback | Contract/dependency map; dispatch flow; capability and conformance gaps |
| C. Graph and planning | Graph team | `GraphExecutor`, graph nodes/optimizer, lazy tensors, materialization, fusion, scheduling and graph lifecycle | Graph execution flow; general-compute versus NN-specific responsibilities; planner gaps |
| D. Async execution and synchronization | Execution-semantics team | Queues, completion/futures, dependencies, cancellation, errors, shutdown, host/device synchronization and in-flight resource use | Execution completion model; synchronization and failure-path requirements |
| E. Memory ownership migration | Memory team | `TensorStorage`, `TensorAllocator`, `CpuBuffer`, arena storage, pools, views/aliases and all relevant consumers | Ownership/lifetime matrix; migration map; compatibility and test plan |
| F. Tests, benchmarks and observability | Quality/performance team | Cross-backend correctness, lifecycle/concurrency tests, dispatch benchmarks, diagnostics and tracing | Coverage matrix; independent reference strategy; reproducible benchmark plan |

The audits in A–F can proceed concurrently. Teams may prepare isolated prototypes and tests, but must not independently publish competing shared contracts.

### Required dependency order for production changes

The implementation path is dependency-aware:

1. **Memory ownership contract:** define owned, borrowed, retained-view and copied resources, including release and failure behavior.
2. **Execution lifetime contract:** define how queued/in-flight work retains resources until completion, and how synchronization, cancellation and shutdown interact with ownership.
3. **Backend execution contract:** define provider-neutral operation submission, capability checks, completion/error reporting and explicit fallback behavior.
4. **Graph planning contract:** define graph materialization, dependencies, scheduling and optimization against the agreed execution semantics.
5. **Runtime integration:** integrate provider discovery, selection and lifecycle without importing AQLI serving responsibilities into Aljabr.
6. **Conformance and performance validation:** run correctness, lifecycle, concurrency and representative benchmarks against independent references.

These are merge/integration gates, not barriers to investigation. For example, graph and runtime teams can map current behavior while memory and async teams design the lower-level contracts. Production changes that depend on an unsettled contract must remain isolated prototypes or be explicitly marked provisional.

### Cross-team coordination rules

- Appoint one architecture coordinator to maintain the shared decision log, resolve ownership conflicts and review cross-cutting contracts. The coordinator should not become the sole implementer.
- Each workstream has one accountable owner. Shared API/SPI files have one designated change owner at a time.
- Start with an audit PR or written findings before broad implementation. Separate **observed facts**, **risks**, **proposals** and **implemented changes**.
- Every proposal identifies source paths, current consumers, dependency direction, compatibility impact, migration steps and tests.
- Do not create a universal execution framework, plugin registry, scheduler or abstraction layer unless concrete current consumers require it.
- Keep Aljabr's execution model general-purpose. AQLI owns inference request scheduling, serving lifecycle, deployment and serving orchestration; Tafkir owns training workflow orchestration.
- Preserve the pure-Java CPU/reference path as a correctness baseline. Accelerated providers must conform to the same semantics; benchmarks alone do not establish correctness.
- Keep persistent storage/database concerns separate from tensor allocation and execution memory.
- Do not treat tensor ownership lifetime as sufficient protection for asynchronous device work. In-flight operations need an explicit completion/resource-lifetime guarantee.
- Use focused PRs. State the workstream, upstream dependencies, contract/gate satisfied, compatibility notes and exact validation performed. Avoid simultaneous edits to shared contracts; rebase/reconcile rather than overwrite another team's work.
- Do not claim tests, hardware validation, performance gains or completed migrations unless they were actually run and recorded.

### Workstream acceptance criteria

Before an audit is considered complete, it must provide:

1. A source-backed map of the current implementation and its consumers.
2. A dependency/lifecycle diagram or equivalent concise explanation.
3. Confirmed defects and gaps, each distinguished from unverified hypotheses.
4. A minimal target contract and explicit non-goals.
5. A migration sequence that preserves working behavior and identifies compatibility risks.
6. Deterministic tests, failure-path tests and independent correctness references where applicable.
7. A list of parallelizable follow-up tasks and the dependencies that must be sequenced.
8. A recommendation: retain, consolidate, move to another project, deprecate or remove—with evidence and consumer analysis.

For the first execution increment, prioritize completing the six audits and agreeing on memory ownership plus asynchronous execution lifetime. Do not begin a broad `ComputeBackend` rewrite or graph-runtime redesign before those contracts are reviewed.

## Engineering principles

- Inspect the owning module, its callers, tests, and existing conventions before changing code.
- Prefer small, cohesive changes with explicit contracts, deterministic behavior, and useful failure messages.
- Preserve binary compatibility and validate native/FFM signatures together. Keep Java layouts, native declarations, exported symbols, and argument order synchronized.
- Do not silently turn unsupported shapes, formats, or backends into success. Validate dimensions, byte sizes, alignment, batch bounds, and native return codes.
- For Metal code, keep dispatch policy separate from kernel correctness. Never widen an automatic dispatch range based only on a benchmark or parity between two optimized kernels.
- Use independent references where possible: compare batched rows with repeated single-row production calls, and use representative format-valid fixtures rather than arbitrary byte patterns alone.
- Keep performance claims scoped to the exact device, shape, data format, warmup, and measurement method. Isolated kernel timings are not end-to-end model throughput.
- Do not claim local hardware validation unless the corresponding test was actually run on that hardware.
- Do not claim a capability is implemented, validated, stable, accelerated, or distributable merely because its API, descriptor, or provider declaration exists.

## Shared numerical primitives (`aljabr-numerics`)

- `:plugins:ml:aljabr-numerics` is a **zero-runtime-dependency** pure-Java foundation for reusable numerical primitives. Any Aljabr module (`core`, `engine`, `models`, `plugins`, `backend`) may depend on it without introducing cycles or dependency bloat.
- **Reuse before duplicating:** Do not add private copies of compensated summation, error/gamma special functions, SplitMix64 mixing/RNG, stable norms, tolerances, or precision checks. Use `tech.kayys.aljabr.numerics`:
  - `CompensatedSum` (defaults to `NonFinitePolicy.REJECT`; pass `NonFinitePolicy.ALLOW` for IEEE-754 `NaN`/`±Inf` propagation, as used by `aljabr-dataframe`)
  - `SpecialFunctions` (`erf`, `erfc`, `gamma`, `logGamma`, `digamma`, `beta`, `logBeta` — bit-reproducible via `StrictMath`)
  - `SplitMix64` (including `SplitMix64.mix64(long)`) and `RandomSource`
  - `StableNorm`, `Tolerance`, `NumericalPrecision`, `NumericalChecks`, `NonFinitePolicy`, `GammaFunctions`, `Chebyshev`
- Keep `aljabr-numerics` free of dependencies on `core`, `spi`, `tensor`, or third-party libraries so every module can consume it cleanly.

## Current Metal Q4_K dispatch policy

- Batch size 1 uses the single-row Q4_K path.
- Batch sizes 2–15 use B4 (the current production correctness-validated range).
- Batch sizes above 15 must use MR4; preserve the B4 threshold at 15 until broader correctness and performance evidence justifies changing it.
- Explicit forced B4/MR4 selection is for opt-in tests/benchmarks, not a production routing API.
- A benchmark comparing B4 against MR4 does not establish correctness against an independent reference.
- Any change to this policy must include production-entry-point tests comparing every batched output row against repeated single-row calls, including boundary sizes 15, 16, and 17 and larger batches.

## Tests and validation

- Run the narrowest relevant unit test first, then the owning module's test task, followed by broader checks when practical.
- Metal GPU tests require macOS with a working Metal device and a freshly built native library. CI on non-Apple hosts cannot substitute for those hardware checks.
- Before interpreting a Metal test result, verify which dylib was loaded; prefer the module-local build output over an installed copy to avoid stale-library false results.
- For Q4_K production-dispatch changes, exercise the public production batch binding, compare each row to a repeated batch-size-1 invocation, assert finite outputs, and use a documented tolerance.
- Keep synthetic deterministic fixtures for reproducibility, but add format-valid representative quantization data and multiple shapes before making broad claims.
- Benchmark only after correctness checks pass. Include warmups, repeated samples, median/percentile reporting, and CSV output where the project already follows that convention.
- Document validation status, known limitations, and exact hardware/test scope alongside performance changes.
- If a build or test cannot be run in the available environment, state that explicitly; never imply it passed.

## Repository workflow

- Work on the task branch requested by the maintainer. Do not force-push, reset, or overwrite divergent work.
- Preserve uncommitted work and backups. If local and remote histories diverge, inspect and reconcile explicitly rather than discarding either side.
- Keep commits focused and messages descriptive. Do not merge or change the default branch unless explicitly requested.
- Ask the maintainer to run local tests only when the result depends on their Apple Silicon/Metal hardware or other unavailable local environment; complete code inspection, implementation, documentation, and CI-oriented work autonomously first.
- Never report a test, build, benchmark, or hardware validation as passing unless its output was observed.

## SDK-first design

The public Java SDK is the primary product surface of Aljabr. CLI tools, notebooks, examples, model runners, integrations and downstream products are consumers/adapters of the SDK—not alternate implementations of its semantics.

- Design and review public SDK contracts before building CLI commands, notebook helpers, demos or product-specific integrations on top of them. Start from real Java consumer workflows and make the library usable without launching a CLI or runtime process.
- Keep public APIs idiomatic, composable, discoverable, documented and independently consumable through published artifacts. Prefer stable Aljabr-owned types and explicit lifecycle/ownership contracts over leaking implementation-library types.
- Keep convenience layers thin: builders, facades and adapters should delegate to canonical SDK contracts and must not fork validation, defaults, numerical semantics, provider selection mechanics or execution behavior.
- Ensure the same SDK contract is usable from ordinary Java code, Gradle/Maven applications, JBang, JShell and notebooks. Examples and tooling demonstrate the SDK; they do not define a second programming model.
- Treat API compatibility, dependency footprint, JDK baseline, resource ownership, error semantics and module publication as part of SDK design—not cleanup work after implementation.
- Do not expose internal implementation classes merely to make integration easier. Promote a type to public API only when its semantics, ownership, compatibility expectations and consumer value are understood.
- For every public feature, document the smallest artifact/dependency needed, supported usage, lifecycle/close behavior, errors, capability constraints and a runnable Java example.
- Validate SDK usability from an external consumer perspective where practical: compile a small consumer against published or publish-to-local artifacts, without depending on repository-internal source sets or implementation modules.

## Capability-based architecture

Capabilities—not model names, file extensions, backend names or product-specific modes—are the primary way to describe what Aljabr components can do and what an execution path requires.

- Express reusable functionality through stable, Aljabr-owned capability identifiers and descriptors with explicit versions, constraints and semantics. Reuse the canonical capability registry/contracts; do not invent parallel boolean flags, string switches or ad hoc capability maps.
- Model capability dimensions at the right level: operation/domain support, dtype, shape/layout, precision, device, memory, determinism, batching, streaming, quantization, distribution and relevant format/architecture constraints. Include only dimensions that are meaningful and enforceable for that capability.
- Separate a model/format's requirements from a provider's supported capabilities. A model family or file format must not imply that a particular provider can execute it; compatibility is an evaluated relationship with explicit evidence and diagnostics.
- Select execution paths by matching requested requirements against declared, installed, available, compatible and validated capabilities. Keep these states distinct. A declaration alone is not proof of runtime availability, correctness or performance.
- Prefer capability queries and composable operation support over hard-coded checks such as model-name lists, file-extension branches, backend-name conditionals or universal supports-everything flags. Where format/model-specific handling is genuinely required, isolate it in the owning adapter and translate into shared contracts.
- Keep capability discovery separate from product policy. Aljabr provides descriptors, compatibility evaluation, provider initialization and explainable outcomes; AQLI or another consuming application chooses product-specific profiles, priorities and serving policy.
- Make unsupported, unavailable, incompatible, unvalidated and failed outcomes distinguishable. Never silently fall back in a way that violates explicit precision, device, determinism, memory, format or other caller constraints.
- Keep capability contracts extensible without requiring every consumer/provider to implement unrelated optional methods. Use focused capability interfaces or descriptors and compose them where appropriate; avoid giant universal interfaces and speculative one-interface-per-operation designs.
- Capability metadata must not redefine computational semantics. Dtype, shape, error, ownership and numerical behavior remain defined by the canonical SDK/API contracts; providers advertise whether and under what constraints they implement them.
- Add capability-specific conformance tests against independent references where possible. Test positive and negative constraints, boundary shapes, lifecycle, fallback/selection explanations and external-provider interoperability.
- Do not claim a model, format, operation or provider is supported merely because its name is recognized or its descriptor exists. Report the exact capability coverage, constraints, provider and validation evidence.

## Developer experience and extension ecosystem

Aljabr is a Java-native computational framework for research, development, education and production use. Its intended breadth is comparable to foundational parts of NumPy, SciPy, PyTorch and the surrounding scientific Python ecosystem, without promising Python API compatibility.

- Keep the same public Java APIs usable from ordinary Java applications, Gradle/Maven projects, JBang scripts and JShell. Add Jupyter integration where it can reuse the same API; do not create a notebook-only programming model.
- Provide small, executable examples for numerical computing, tensors, linear algebra, statistics, classical ML, neural networks and model execution. Examples must state which artifacts/providers they require.
- Treat JDK 25 as the currently documented project baseline unless a reviewed decision changes it. Verify each downstream artifact's actual bytecode/runtime requirements; do not promise compatibility with older JDKs without testing.
- Use the Java Vector API for optional CPU SIMD implementations. It is an implementation detail behind stable Aljabr contracts, not a required dependency of core consumers. Since it is incubating in the documented JDK 25 baseline, isolate its module/compiler/runtime flags to modules that use it.
- Use FFM for optional native memory and ABI integration where appropriate. Keep layouts, arenas/scopes, handles, alignment, native access permissions and cleanup behind well-defined adapters. FFM use must not force unrelated numerical or statistics consumers to load native libraries. Avoid introducing new JNI dependencies unless an ADR explains why.
- Keep a portable scalar/reference implementation wherever practical. Optimized Vector API, parallel, FFM/native and accelerator paths must pass the same applicable correctness/conformance tests before performance claims are made.
- Separate numerical dtype from storage encoding and quantization format. Define promotion, accumulation precision, casting, overflow and tolerance behavior independently of backend implementation.
- A DataFrame/Series and tabular-data API is a valuable independent data-science extension, not part of the minimal tensor core. It may integrate with Aljabr tensors through explicit conversions/adapters. Keep CSV/JSON/Parquet/Arrow/SQL connectors and large data engines optional; do not make tensor or statistics consumers depend on them.
- DataFrame operations (selection, filtering, joins, grouping, aggregation, missing values, reshape and window operations) belong to the tabular-data layer. General probability, inference tests and distributions belong to statistical computing. ML feature transforms/pipelines belong to the ML/data-preparation layer. Avoid duplicating algorithms across these boundaries.
- Do not create a repository or Gradle project for every named Python analogue. Prefer cohesive, independently consumable artifacts and split only when API ownership, dependency isolation, maintainers and tests justify it.
- External libraries may be integrated behind Aljabr-owned adapters after license, JDK, numerical behavior, dependency and native-runtime review. Do not recreate mature libraries solely to imitate Python package names.

## Capability and roadmap status language

Use explicit status for roadmap and documentation claims:
- **Target:** intended architecture; not implementation evidence.
- **Planned:** accepted work with no implementation yet.
- **In progress:** implementation exists but acceptance criteria are incomplete.
- **Implemented:** code exists and focused tests pass.
- **Validated:** relevant conformance and compatibility tests pass in the stated environment.
- **Stable:** public compatibility and support policy are established.
- **Optimized:** benchmark evidence shows an improvement under documented conditions.

Never equate source presence, Gradle inclusion, provider declaration, or a passing compilation with a validated capability. Keep capability inventories dated and distinguish source inspection from executed tests.

## Autograd and optimizer boundaries

- Tensor autograd is a reusable numerical capability, not a training workflow. The target module is `:plugins:ml:aljabr-autograd` at `plugins/ml/aljabr-autograd`; keep the established Java package `tech.kayys.aljabr.autograd` unless a reviewed compatibility decision requires otherwise.
- Do not treat the legacy `plugins/ml/autograd` project as a working tensor autograd engine. Its current graph engine operates on external IR graph types, has incomplete gradient rules, and is excluded from the default build due to unpublished IR/trainer snapshot dependencies. Audit actual consumers before migrating or removing legacy code.
- The tensor module must not depend on the autograd implementation. Design a narrow, acyclic integration point for operation recording and backward execution. Keep backend implementation details, native memory types and accelerator-specific buffers out of autograd's public contracts.
- Define graph ownership, saved-tensor lifetime, gradient accumulation, scalar/non-scalar backward seeding, no-grad scopes, broadcasting reduction, unsupported-operation behavior and repeated-backward semantics before broad implementation.
- Validate every supported gradient rule with analytical tests and finite-difference checks. A forward operator existing does not imply its derivative is implemented. Missing rules must fail explicitly; never silently skip gradient propagation.
- Optimizer algorithms are independent of graph construction and belong in a separately consumable `:plugins:ml:aljabr-optim` module after parameter update/resource ownership semantics are correct. Optimizers should consume gradients without requiring a dependency on the autograd engine.
- Tafkir owns training workflow orchestration, datasets/pipelines, experiment lifecycle and fine-tuning. Do not put trainers or training loops in the autograd module.
- Do not bulk-move the legacy autograd project. Audit trainers, data loaders, metrics, augmentation, model hub/export and IR graph differentiation independently; move each only to an established owning module with real consumers and tests.
- See [ADR-0004: Tensor Autograd and Optimization Module Boundaries](docs/architecture/ADR-0004-AUTOGRAD-AND-OPTIMIZATION-BOUNDARIES.md) for the migration sequence and acceptance criteria.


## Triad ecosystem alignment: Aljabr, Tafkir, and AQLI

The product-level direction for the Java AI/ML ecosystem is described in the [Triad Ecosystem Vision](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/TRIAD_ECOSYSTEM_VISION.md). Aljabr is one independently usable product in that triad; do not interpret the ecosystem goal as permission to absorb the responsibilities of Tafkir or AQLI.

- **Aljabr owns the reusable framework and compute foundation:** tensor and numerical semantics, operators/kernels, model abstractions and reusable model execution, formats, tokenizers, autograd/optimizers and ML primitives where implemented, backend/provider SPIs, and optional native/accelerated providers.
- **Tafkir owns training workflows:** training loops, fine-tuning/adaptation orchestration, datasets/batching pipelines, evaluation workflows, and training lifecycle built on Aljabr. Aljabr may provide reusable algorithms and primitives but must not own Tafkir's workflow policy.
- **AQLI owns inference and production serving:** model serving, request scheduling, inference runtime lifecycle, deployment, streaming, service APIs, and production operations. Aljabr provides reusable computation/model-execution primitives, not the serving control plane.
- Aljabr must remain independently consumable without AQLI or Tafkir. Never introduce a dependency on either project into foundational Aljabr modules.
- The triad should support embedded Java libraries, Java SDKs, CLI tools, JBang/scripts, JShell/Jupyter workflows, and production AQLI runtime deployments. Aljabr APIs should be usable directly from Java applications and scripts without launching an AQLI process.
- Keep adapters and entry points thin: CLI, notebooks, REST, and gRPC must not become independent owners of computation or model semantics.
- Aim for practical capability coverage of workflows commonly served by PyTorch, Hugging Face Transformers, and scikit-learn, but do not claim blanket or drop-in parity. Track each capability as implemented, partial, experimental, planned, or unsupported, with tests, examples, provider/format constraints, and known limitations.
- Framework-generic numerical/statistical/ML algorithms belong in Aljabr only when they are reusable framework capabilities. Training workflow orchestration belongs in Tafkir; inference-serving and production policy belong in AQLI.
- Prefer portable, documented public contracts and artifacts so work developed with Aljabr/Tafkir can be consumed by AQLI without duplicate compute stacks or format-specific ownership confusion.

## 16. Unified Java-native scientific and AI development experience

Aljabr is not only an ML/AI engine. It is a general-purpose Java computational framework spanning mathematics, numerical computing, statistics, scientific computing, data abstractions and machine learning. AI/ML tensors are a first-class capability and must receive deep investment, but they must not force unrelated scientific consumers to depend on neural-network, model, accelerator or serving modules.

The target is one coherent Aljabr-owned programming model across these capabilities, with independently selectable artifacts and optional providers. Do not reproduce Python package fragmentation as a set of unrelated Java APIs. Integrate useful existing Java/scientific libraries through replaceable adapters while retaining Aljabr-owned public types, semantics, diagnostics and lifecycle rules.

### Programming styles

Support several idiomatic Java entry styles over the same underlying contracts; these are complementary facades, not separate frameworks:

- **Traditional/object-oriented:** explicit types, constructors, interfaces and ordinary Java control flow for maximum transparency and debuggability.
- **Fluent/compositional:** builders and method chaining for readable pipelines, tensor expressions, model composition and configuration.
- **Declarative/annotation-assisted:** annotations and generated metadata for model discovery, parameter/configuration metadata, validation and documentation. Annotation processing or generated code is preferred over reflection-heavy hot paths.
- **Functional/composable:** typed functions and transformations for datasets, preprocessing, operators and scientific workflows.

Never require annotations, builders or a DSL to use the framework. Every convenience style must preserve an escape hatch to the explicit API and must not create hidden execution semantics.

### Memory, ownership and zero-copy

Treat resource safety as part of the public programming model, not an implementation detail. Document and test ownership, borrowing, aliasing, mutation, close/lifetime, thread access, cancellation and cleanup for heap, off-heap, mapped, native and device storage. Make view-versus-copy behavior observable. Provide safe defaults plus explicit advanced control through scoped arenas/allocators, memory pools, mapped storage, pinned memory and asynchronous transfers where supported. Zero-copy is a capability with precise preconditions, not a blanket promise; expose when conversion, materialization or device transfer occurs.

### Model, algorithm and runner extensibility

Make it straightforward for external projects to add a model family, scientific algorithm, operator, format adapter, dataset source or execution provider using small versioned Aljabr-owned contracts. Provide extension templates/examples, capability descriptors, registration/discovery, lifecycle rules, diagnostics and conformance test kits. Keep model architecture/weight-format compatibility separate from execution-provider support.

A reusable Aljabr model runner is a library-level composition/execution facility, not a serving control plane. It may provide model construction, input/output contracts, preprocessing/postprocessing composition, execution options, inspection and resource lifecycle. AQLI continues to own production inference serving, request scheduling, streaming and deployment operations. Tafkir owns higher-level training loops/workflows, dataset orchestration and adaptation policy; Aljabr owns reusable tensor, autograd, loss, optimizer and training-computation primitives.

### Multimodal and generative capability

Multimodal is a foundational model-composition concern, not a text-only special case. Architecture capabilities should cover text, image, audio, video, spatial/3D and combinations, including modality encoders, projections, fusion, cross-attention, temporal/spatial representations and modality-aware preprocessing.

Diffusion and other iterative generative families are first-class model/algorithm capabilities alongside autoregressive models, embedding models, classifiers and discriminative models. Provide reusable noise schedules, samplers/solvers, timestep/conditioning abstractions, latent/tensor workflows and scheduler-independent model contracts where justified. Do not put diffusion-specific semantics into the generic Tensor API or assume every generative model belongs to AQLI's token-generation loop. Keep model-family implementations optional and independently consumable.

### Developer workflows and ecosystem compatibility

The same published Java APIs must work in ordinary applications, Gradle/Maven projects, JShell, JBang and Jupyter through established Java kernels (for example IJava). These are different entry points to one API, not separate runtimes. Provide tested examples, dependency snippets, expected output, lifecycle guidance and promotion paths from an experiment to a production project. Do not make a custom notebook kernel a prerequisite.

Interop with Java libraries and data formats is encouraged through explicit adapters and conversion boundaries. Document dtype, null/missing-value, shape, layout, ownership, aliasing and copy semantics. Third-party types, exceptions and lifecycle assumptions must not leak into stable Aljabr public APIs.

### Packaging, profiles and tree-shaking

Prefer dependency-graph minimization over claims of automatic tree-shaking. Publish cohesive feature artifacts; a BOM aligns versions only; optional starter bundles provide curated combinations. Define documented consumer profiles (for example numerics, scientific, statistics/data, tensor, ML, multimodal, training-primitives, CPU, accelerator, research and embedded/minimal) as dependency recipes or tested distribution bundles, not mandatory runtime modes. Keep providers, model catalogues, dataset connectors, native runtimes and training-only features opt-in.

JPMS/jlink, GraalVM Native Image and bytecode/resource shrinking may improve packaging after module metadata, reflection, ServiceLoader, FFM, resources and provider discovery are tested. Do not promise that a BOM removes dependencies or that class-level tree-shaking can compensate for a monolithic artifact. Test clean external Gradle and Maven consumers for each supported profile, including dependency reports, published metadata, startup/runtime behavior and optional-provider absence.

### Developer tooling and diagnostics

Treat tooling as a product capability: model/algorithm inspectors, graph and shape inspection, parameter/state summaries, numerical assertions and gradient checks, NaN/Inf diagnostics, backend/provider explainability, memory/copy/transfer visibility, per-operation profiling and JFR integration. Diagnostics must identify the operation, input shapes/dtypes/layouts, violated constraint, selected provider and actionable remediation without leaking provider-specific exceptions as the public contract.

### Scientific capability breadth

The framework scope includes numerical foundations, math, linear algebra, probability, statistics, optimization, scientific algorithms, structured/tabular data, dataset access/transforms, classical ML, tensors, autograd, neural networks, multimodal and generative models. Keep these capabilities cohesive and independently selectable. Dataset abstractions in Aljabr should cover reusable in-memory/streaming source and transformation contracts needed by computational workflows; Tafkir owns higher-level training dataset pipelines and experiment orchestration. DataFrame semantics remain an optional tabular extension, not part of the minimal tensor core.

### Acceptance gates

A new public capability or convenience layer must demonstrate: (1) Aljabr-owned semantics and API; (2) a useful independent dependency boundary; (3) explicit memory/lifecycle and error behavior; (4) reference correctness and conformance tests; (5) tested examples in the relevant Java workflows; (6) compatibility with supported profiles and published artifacts; and (7) no inversion of AQLI/Tafkir/product ownership. Mark target, planned, implemented, validated, stable and optimized status separately.

## 17. SDK audit execution gate

Before adding new public SDK abstractions or reorganizing modules, consult `docs/architecture/SDK_CAPABILITY_AUDIT.md`. Treat its findings as an initial repository inventory, not a certification of runtime support. Verify current source, implementations, dependency metadata, tests and external-consumer behavior before changing contracts. Use the audit's status vocabulary (present, implemented, tested, validated, supported, experimental, planned, legacy) consistently. Prefer small compatibility-preserving increments and keep the Tensor/memory API, model-extension path and publication graph evidence-driven.

## 18. Developer tooling implementation gate

Use `docs/architecture/DEVELOPER_TOOLING.md` as the source of truth for developer-facing diagnostics, inspection, profiling, memory tracing and numerical validation. Keep diagnostics contracts dependency-light and optional. Measurements must distinguish measured from estimated, host from device, and asynchronous launch from synchronized execution. Never expose tensor contents or sensitive inputs by default. Prefer JFR/JMH and optional ecosystem adapters over custom replacements. Do not introduce a monolithic tooling artifact or couple Aljabr core to AQLI, Tafkir, notebooks, dashboards or exporters.


## 19. Seven engineering principles — mandatory design and review rules

Apply these principles proportionally. They are decision rules for reviewing real changes, not a requirement to introduce an interface, module, abstraction or design pattern for every noun.

### 19.1 Separation of concerns and ownership

Every component must have one clear primary responsibility and an identifiable owning layer:

| Concern | Aljabr ownership | Boundary |
|---|---|---|
| Public SDK/API | Stable Java types, computational semantics and library contracts | Entry points adapt to the API; they do not fork its semantics |
| CLI and developer tools | Thin command parsing, validation, presentation and diagnostics | No kernels, model execution engines, provider implementations or duplicated business rules in command handlers |
| Model construction/loading | Reusable model configuration, architecture composition, format adapters, tokenizer/preprocessor contracts and weight decoding/loading primitives | Keep file-format parsing separate from architecture construction and execution; CLI delegates. AQLI owns serving-time model/session lifecycle and loading orchestration |
| Execution | Reusable operation/model execution plans, execution contexts and execution primitives | Keep execution mechanics separate from product workflow and deployment lifecycle |
| Provider/backend integration | Provider SPI, capability declarations, compatibility evaluation, conformance, resource adapters and backend implementations | Aljabr exposes explainable selection/initialization mechanisms; the consuming application/runtime owns product-specific policy. Implementations depend on stable contracts; public APIs do not depend on a concrete backend |
| Scheduling | Local execution ordering/resource coordination only where it is part of a reusable computation contract | AQLI owns inference-request scheduling, admission, batching policy and serving lifecycle; Aljabr does not own cluster/cloud scheduling |
| Streaming | Reusable data/operation stream contracts where they are computational primitives | AQLI owns token/response streaming, client backpressure and serving cancellation policy |
| Configuration | Each setting has one authoritative owner, schema, default and validation point | Aljabr owns provider technical configuration and capability constraints; AQLI owns serving/runtime profiles and provider-selection policy; adapters translate rather than shadow settings |

Do not infer ownership from a package name or current file location. Verify callers, dependencies, lifecycle and consumers before moving code. A CLI command may orchestrate calls, but must not become the owner of the underlying computation. A model loader must not become a model runner, and a model runner must not become a serving runtime.

### 19.2 SOLID, applied pragmatically

- **Single Responsibility:** split a class when it has independent reasons to change, not merely because it has multiple methods.
- **Open/Closed:** use existing SPIs and composition for genuine extension points; do not make every implementation pluggable by default.
- **Liskov Substitution:** implementations of a public contract must preserve its documented semantics, errors, lifecycle and resource guarantees.
- **Interface Segregation:** keep consumer-facing contracts focused; do not force simple consumers to implement unrelated lifecycle, diagnostics or optional capability methods.
- **Dependency Inversion:** domain/public contracts must not depend on CLI, concrete providers, native runtimes or product-specific orchestration.

Prefer a direct cohesive class over a speculative interface hierarchy. Introduce an abstraction when there are multiple real implementations, a stable extension boundary, a test seam, or a demonstrated reduction in coupling.

### 19.3 Single source of truth

- One canonical public contract for each concept: tensor/storage ownership, model identity/configuration, format metadata, capability IDs, provider lifecycle, execution options, errors and streaming semantics.
- One authoritative owner for each configuration value, default, precedence rule and validation rule. Document overrides explicitly; do not silently keep parallel copies.
- Reuse canonical registries, descriptors, parsers, validators and conversion paths. Thin adapters may translate external representations but must delegate to the canonical implementation.
- Do not duplicate model-family logic in format loaders, CLI commands, backend implementations or downstream products.
- When two existing abstractions overlap, map their callers and compatibility constraints, choose the canonical direction, and migrate incrementally. Do not add a third abstraction to hide the conflict.
- Generated metadata and documentation should derive from authoritative declarations where practical; avoid hand-maintained competing capability inventories.

### 19.4 Correct placement

Place code according to responsibility and dependency direction, not convenience or historical accident:

- Public contracts belong in the smallest stable API/SPI artifact that owns them.
- Provider-specific kernels, native bindings and device resources belong in the provider implementation.
- Format parsing and format-specific weight decoding belong in format adapters; architecture/model composition belongs in model modules.
- CLI parsing/presentation belongs in CLI modules; reusable logic belongs in library modules.
- Tests belong beside the owning module and should distinguish unit, contract/conformance, integration and hardware-specific coverage.
- Test fixtures belong in the narrowest reusable test-fixture source set; do not make production artifacts depend on test utilities.
- Documentation belongs with its audience: root guidance for repository-wide rules, module README/AGENTS for local contracts, architecture/ADR documents for cross-module decisions, and user guides for supported workflows.
- Resources, service descriptors, native binaries and generated sources belong to the module that owns their lifecycle and packaging.

Before moving a type, inspect package/API compatibility, Gradle dependency edges, resource lookup, ServiceLoader metadata, test ownership, published artifact consumers and documentation links.

### 19.5 Reusable, cohesive code

- Prefer composition and small cohesive components over god classes, god files, catch-all managers and utility dumping grounds.
- Apply the same responsibility discipline at every level: method, class, source file, package, Gradle module and subsystem. A well-factored class inside a god file or an over-coupled module is not sufficient.
- A source file should have one clear organizing purpose. Split unrelated types, operation families, policy, algorithms, storage, provider integration and lifecycle code into cohesive files when they have independent reasons to change or distinct ownership.
- Do not use a single class or file as the default home for an entire feature. In particular, avoid monolithic `*Manager`, `*Engine`, `*Service`, `*Factory`, `*Registry`, `*Coordinator`, `*Handler` and `*Utils` types that accumulate unrelated responsibilities. These names are not inherently wrong; the responsibility and dependency structure determine whether a design is cohesive.
- Treat size and complexity as review signals, not arbitrary line-count quotas. Investigate files/classes with many unrelated collaborators, broad mutable state, many public methods, deeply nested control flow, repeated branching on provider/format/model type, mixed I/O and algorithms, or changes that routinely touch unrelated behavior. Split when it improves locality, independent testing, comprehension or change isolation; do not split mechanically to satisfy a numeric limit.
- Keep orchestration thin. A facade may coordinate cohesive collaborators and own a clear lifecycle, but should delegate algorithms, parsing, validation, storage, dispatch and provider-specific behavior to the components that own those responsibilities.
- Keep pure transformations separate from I/O, mutable state, provider lifecycle and orchestration where doing so improves testability or reuse.
- Avoid framework-specific copies of generic numerical, tensor, model or format logic. Put shared behavior behind the canonical Aljabr contract and keep framework adapters thin.
- Reuse existing implementations, contracts, validators, registries, descriptors and conversion paths before adding new ones. When duplication is found, establish the canonical owner and migrate callers incrementally instead of creating another abstraction.
- Do not extract one-use helpers into public APIs without a real reuse or extension case. Package-private collaborators are usually preferable for internal decomposition.
- Avoid both extremes: duplicated implementations and over-generalized frameworks. Reuse should reduce semantic drift, not create indirection without value.
- When decomposing a large class or file, first map its responsibilities, callers, state/resource ownership, dependency edges and tests. Extract one cohesive responsibility at a time, preserve public behavior and compatibility, and add focused tests around the new boundary. Do not combine structural decomposition with unrelated algorithmic optimization.
- Do not create one class per method or wrap every operation in an interface. Introduce a type or abstraction only when it gives a meaningful responsibility boundary, independent lifecycle, reusable behavior, stable extension point or valuable test seam.

### 19.6 Developer experience

- Make the supported module/API entry point discoverable from README, module docs and runnable examples.
- Use consistent names for the same concept across packages, CLI options, configuration, diagnostics and documentation.
- Document prerequisites, dependency coordinates, exact commands, expected output, cleanup and known limitations.
- Keep public APIs idiomatic and composable; preserve explicit escape hatches behind convenience builders, annotations or fluent APIs.
- Provide actionable errors with the failed operation, relevant input/capability constraint, selected provider where applicable, and a practical remediation.
- Make provider selection, copies/transfers, resource use and execution behavior inspectable without requiring provider-specific knowledge.
- Keep examples runnable against published artifacts; label source-tree-only examples and planned APIs clearly.

### 19.7 User experience and operational predictability

- CLI commands must be predictable, discoverable and consistent. Validate arguments early, provide useful help, stable exit behavior and actionable errors. CLI commands are adapters, not alternate owners of SDK behavior.
- Configuration must have documented names, types, defaults, precedence and ownership. Reject conflicting or unsupported combinations instead of silently ignoring them.
- Execution should expose meaningful progress and diagnostics without leaking implementation exceptions or overwhelming normal users.
- Streaming must define ordering, completion, cancellation, backpressure, partial failure and resource cleanup. Never report successful completion before the stream and owned resources reach their defined terminal state.
- Provider fallback must be explicit and explainable; never silently violate requested device, precision, determinism, memory or compatibility constraints.
- Resource ownership and close behavior must be predictable on success, failure and cancellation.
- Distinguish unsupported, unavailable, incompatible and failed capabilities in user-facing errors.

### 19.8 Review checklist

For a structural, API, execution, provider, CLI or documentation change, reviewers should be able to answer:

1. What responsibility does this change own, and what explicitly remains elsewhere?
2. Is there already a canonical API, implementation, configuration or descriptor to reuse?
3. Does the dependency direction remain acyclic and provider/framework neutral?
4. Is each class, package, module, resource, test and document in its proper home?
5. Does the design introduce an abstraction only where it earns its cost?
6. Can a consumer discover, configure, execute, diagnose and clean up the capability?
7. Are error, cancellation, streaming and fallback behaviors explicit and tested?
8. Are claims about implementation, validation and support backed by evidence?
9. Does each changed class and source file have a cohesive responsibility, or is it accumulating unrelated algorithms, state, I/O, policy or lifecycle work?
10. Does a facade/orchestrator delegate to focused collaborators, and are existing reusable contracts and implementations used instead of duplicated logic?
11. If a large class/file was changed, is its responsibility map and decomposition (or reason to keep it cohesive) clear from the design and tests?
12. Is the public SDK the source of truth, with CLI/notebook/integration layers acting as thin consumers rather than alternate APIs?
13. Are execution and extension decisions based on canonical capability contracts and explicit constraints rather than model-name/backend-name conditionals?

If a question is not applicable, say why in the PR rather than adding unnecessary machinery. These principles supplement the existing test, compatibility, provider, memory and hardware-specific rules; they do not override them.


## 20. Diagnostics, observability, and auditability — mandatory framework capability

Treat diagnostics, observability, and auditability as a first-class Aljabr capability across numerical, tensor, model, format, memory, execution, and provider layers. This is not permission to add logging calls indiscriminately or to build a serving control plane.

### Ownership and boundaries

- Aljabr owns framework-level diagnostic semantics, stable diagnostic codes, computational execution events, provider decision explanations, resource/memory lifecycle observations, numerical validation findings, and reproducible execution evidence.
- AQLI owns request/serving telemetry, admission and scheduling decisions, deployment/operational audit, service-level objectives, and production request correlation. Aljabr may accept an explicit correlation context and emit framework events, but must not own AQLI policy or depend on AQLI.
- Tafkir owns experiment/training workflow history and dataset/training lifecycle audit. Aljabr emits reusable computation and optimizer events only where those are genuine framework primitives.
- Farabi and presentation products own research governance, analytics interpretation, dashboards and visualization. Aljabr supplies structured evidence, not a dashboard or governance workflow.
- Keep the diagnostics API JDK-only or dependent on the smallest existing stable API. Logging, metrics, tracing, JFR, OpenTelemetry, Micrometer, JSON/CSV exporters and UI integrations are optional adapters.
- Never require a global singleton, background thread, network exporter, file output, dashboard, agent, or instrumentation dependency for ordinary tensor/model consumers. The disabled/no-op path must be cheap and allocation-conscious.

### Required observability signals

Every relevant capability should expose appropriate, bounded, opt-in signals for:
- **Execution:** operation/model scope start, completion, failure, duration, execution identity, and parent/correlation IDs.
- **Provider decisions:** requested constraints, candidate providers, compatibility/rejection reasons, selected provider, fallback path and initialization outcome. Never silently fall back across an explicit user constraint.
- **Numerics:** shape/dtype/layout validation, non-finite/overflow findings, tolerance/parity results and gradient-check outcomes. Value scans that can synchronize or copy device data must be explicit.
- **Memory and ownership:** allocation/release, retain/borrow/view, copy/materialization, pool reuse, host/device transfer, failure and lifecycle violations, with bytes and storage identity only when known.
- **Performance:** operation/provider/kernel timing, counters and distributions with clock source, warmup policy, sample count, synchronization policy, and host/device attribution.
- **Model and format loading:** format/version metadata validation, tensor mapping/shape mismatches, missing/unexpected weights, conversion decisions and unsupported architecture/operation reasons. Do not expose weight contents.
- **Capability/provider lifecycle:** discovery, declared/installed/available/compatible/validated state transitions, initialization, shutdown and cleanup failures.

Do not instrument every hot-path operation unconditionally. Define explicit scopes, sampling, filters and bounded buffers; ensure event ordering and context propagation are documented for concurrent/asynchronous work.

### Structured diagnostic and audit records

- Diagnostics are immutable structured records with stable code, schema version, severity, category, operation/component, concise message, explanation, remediation, timestamp/clock semantics, correlation/parent IDs and typed context.
- Include relevant input metadata (shape, dtype, layout, device, operation and provider) only when available. Mark missing values as unavailable; never guess.
- Preserve the original cause for programmatic debugging while keeping public exception and diagnostic contracts provider-neutral.
- Distinguish diagnostic findings from audit events and measurements: a warning is not an audit record; a timing sample is not proof of correctness; a provider declaration is not validation evidence.
- Audit events are append-only facts about framework-relevant decisions and lifecycle transitions. Each event identifies actor/source (framework, caller, provider), action, target/resource, outcome, timestamp, correlation ID and schema version. Include before/after values only for safe configuration metadata and only when policy permits.
- Audit history must be bounded/retention-controlled by the consuming application or exporter. Do not silently persist records, create a hidden database, or claim tamper-proof/non-repudiation guarantees. Cryptographic integrity, retention, access control and compliance policy belong to an explicitly selected audit sink/product.
- Never capture tensor values, prompts, user data, credentials, secrets, raw model weights, or arbitrary configuration payloads by default. Redaction and allowlisting are mandatory at export boundaries. Sensitive capture requires explicit opt-in and a documented scope.
- Keep event/diagnostic schemas versioned and deterministic. JSON/CSV/JFR exporters must preserve units, provenance and measured/estimated/unavailable status.

### Evidence and provenance rules

- Every measurement must say measured, estimated, sampled, derived or unavailable; identify host/device, clock, unit, scope (inclusive/exclusive), and synchronization semantics.
- Distinguish wall time, CPU time, asynchronous launch latency and synchronized device execution time. Never compare them as equivalent.
- Memory reports must distinguish logical tensor bytes, physical allocation bytes, retained/peak bytes and estimates. Never label an estimate as measured usage.
- Provider/model compatibility and validation reports must include the tested API/provider/model/format versions and relevant environment constraints.
- Numerical audit reports should record reference implementation, seed/determinism conditions, tolerance, comparison count, mismatch count and max absolute/relative error where applicable.
- Performance reports should record build/runtime/JDK, provider/device, shape/dtype, warmup, sample count, statistic and benchmark method. JMH remains the preferred JVM microbenchmark harness.
- Do not call an execution reproducible unless inputs/configuration, seeds, provider, versions and relevant nondeterminism constraints are captured sufficiently to reproduce it.

### Review and acceptance gate

For any new or changed public operation, model, format, memory path or provider:
1. Identify the relevant diagnostic/error codes and failure context.
2. Explain provider selection, fallback and unsupported-capability outcomes.
3. Cover resource allocation/ownership/cleanup and failure/cancellation paths.
4. Add opt-in observability at meaningful boundaries without hidden hot-path cost.
5. Add audit events for consequential framework decisions and lifecycle transitions where evidence is needed.
6. Test disabled/no-op behavior, event ordering/correlation, boundedness, redaction, exception paths and concurrency as applicable.
7. Document what is measured versus estimated and which exporter/adapters are optional.
8. State exactly which tests were run; source presence or compilation is not validation.

A feature is not observability-ready merely because it logs an exception or exposes a metrics counter. It must be diagnosable, explainable, privacy-safe, bounded, testable and useful without coupling core computation to a product runtime.


### 20.1 Existing diagnostics foundation — reuse before extending

The canonical starting point is `core:aljabr-diagnostics`. Extend its existing `Diagnostic`, `DiagnosticSeverity`, `DiagnosticSink` and `DiagnosticFormatter` contracts; do not create a competing diagnostics artifact or duplicate the existing API.

New integrations should prefer `DiagnosticContext` and `Diagnostic.withContext(...)` for bounded correlation/parent IDs and explicit operation/component/provider metadata. Keep existing map-based constructors source-compatible. Use `DiagnosticSink.noop()` (the shared `DiagnosticSink.NOOP`) for disabled diagnostics. Do not introduce implicit ThreadLocal context propagation or capture unreviewed payloads as context attributes.


### 20.2 Explicit execution lifecycle scopes

The diagnostics foundation now includes explicit execution lifecycle contracts in `core:aljabr-diagnostics`:

- Use `ExecutionScope.start(context, observer)` around meaningful computation boundaries. The context must explicitly provide a correlation ID and operation; pass parent IDs when creating child scopes.
- Emit STARTED followed by exactly one terminal event: SUCCEEDED, FAILED or ABANDONED. Closing an unfinished scope records ABANDONED; closing a completed scope is harmless.
- Use monotonic elapsed nanoseconds for duration. Wall-clock timestamps identify event occurrence only; do not derive elapsed time from wall-clock subtraction.
- Failure events expose exception class identity only. Do not export exception messages or stack traces through lifecycle context by default.
- Observer callbacks are synchronous and should be fast/non-blocking. Runtime exceptions are isolated and retained on the scope through `observerFailure()`; fatal errors are not swallowed.
- Context propagation is explicit across nested and asynchronous work. Do not add ThreadLocal propagation, background dispatch, implicit buffers or persistence.
- Lifecycle events are observations, not diagnostics, audit facts or metric samples. Add separate contracts only when their semantics and delivery guarantees are defined.
- Test start/terminal ordering, abandoned scopes, observer failure isolation, privacy, duplicate completion and context requirements. Keep observer-disabled paths cheap.


#### Execution-boundary integration requirements

- Instrument model-level execution boundaries before adding instrumentation to tensor primitives or kernels. Never emit one lifecycle event per token, tensor element or kernel launch unless a separately measured profiling mode explicitly requests it.
- The GGUF inference API accepts an explicit `ExecutionObserver`; its default is the shared no-op observer. Preserve existing constructors and keep observer injection caller-controlled.
- GGUF synchronous inference emits one `gguf.infer` lifecycle scope with an opaque generated correlation ID and backend identity. Do not attach prompts, request messages, user/session IDs, model paths or arbitrary request metadata to the event context.
- Keep execution-observer failures isolated from inference and expose an engine-level failure count. Do not silently turn observer failures into inference failures.
- Streaming lifecycle scopes must be added only with correct subscription, cancellation, failure and termination semantics; do not close a stream scope when the `Multi` is merely constructed.
- GGUF `infer(...)` and `executeAsync(...)` are adapters over the same synchronous `execute(...)` boundary. Keep exactly one `gguf.infer` lifecycle scope in that boundary; do not add a second async-wrapper scope or duplicate correlation IDs.
- The current worker-pool async adapter does not promise interruption of an in-progress backend call when its subscription is cancelled. Do not report backend cancellation as ABANDONED unless the backend execution itself is actually cancelled; document the limitation and preserve the eventual synchronous success/failure observation.


#### Reactive streaming lifecycle requirements

- For Mutiny streams, create lifecycle scopes inside a deferred subscription supplier, never while constructing the `Multi`.
- Distinguish normal completion (SUCCEEDED), upstream failure (FAILED), and downstream cancellation (ABANDONED). Always release active-execution accounting exactly once on termination.
- Keep stream execution cold/deferred where the backend contract is cold. Do not share one `ExecutionScope` across multiple subscribers; each subscription gets its own correlation ID and lifecycle.
- Count observer failures after terminal callbacks have run. Runtime observer failures must not replace stream items, completion, failure or cancellation semantics.
- Test that no STARTED event occurs before subscription, plus success, failure, cancellation, context-aware delegation, and no-op observer behavior.

#### GGUF model lifecycle requirements

- Observe successful backend creation and model unload/cleanup through explicit execution scopes named `gguf.model.load` and `gguf.model.unload`.
- Resolve provider selection first; the load scope identifies the selected provider and measures backend creation/initialization plus registration. Provider-selection decisions remain separate provider-decision events.
- Unload scopes identify the backend being closed. Engine shutdown must retain per-model cleanup visibility rather than collapsing multiple backend releases into one ambiguous event.
- Keep model IDs, filesystem paths, model metadata/configuration maps, prompts and weight details out of lifecycle context by default. Use opaque generated correlation IDs and provider identity only.
- Preserve backend exceptions and cleanup semantics. Observer RuntimeExceptions must never change load, unload or close behavior; fatal JVM errors must propagate.
- Test load success/failure, unload success/cleanup, privacy, observer-disabled behavior and observer-failure isolation.

#### GGUF embedding lifecycle requirements

- Observe GGUF embedding execution with an explicit `gguf.embed` scope created inside the deferred `Uni` subscription supplier, not while the `Uni` is assembled.
- Emit STARTED per subscription; map item emission to SUCCEEDED, upstream failure to FAILED and downstream cancellation to ABANDONED.
- Release active-execution accounting exactly once for success, failure, cancellation and synchronous backend-construction failure.
- Keep input text, request IDs, model IDs, paths, arbitrary request parameters and embedding vectors out of lifecycle context. Provider identity and generated correlation ID are sufficient.
- Runtime observer failures must not change the embedding result or failure. Fatal JVM errors propagate and must not leak active counts.
- Test deferred invocation, success, failure, cancellation, observer failure isolation and no-op behavior.


#### GGUF provider probe lifecycle requirements

- In AUTO provider selection, observe each available provider's model-readiness probe with a separate `gguf.provider.probe` execution scope. The scope measures only the probe call, not the subsequent selection decision or backend construction.
- Keep provider decision outcomes on `ProviderDecisionObserver`; do not duplicate SELECTED, NOT_READY, UNAVAILABLE or PROBE_FAILED decisions as lifecycle attributes.
- Explicit provider selection intentionally bypasses readiness probing and must not emit a probe scope.
- Keep model paths, model IDs, probe details, capability maps and provider exception messages out of lifecycle context. Use an opaque correlation ID and provider identity only.
- Preserve AUTO fallback behavior: a failed probe emits FAILED, then selection may continue to the next candidate. Fatal JVM errors propagate after the scope is failed.
- Preserve a direct no-op path with no scope/context allocation. Isolate observer RuntimeExceptions and count them through the existing execution-observer failure counter.
- Test successful probes, failed probes, fallback/decision separation, privacy, explicit-selection bypass and no-op behavior.


#### GGUF engine shutdown cleanup requirements

- Engine shutdown must attempt to close every backend captured at the start of shutdown, even when an earlier backend's `close()` throws.
- Detach the backend registry and mark the engine uninitialized before invoking backend cleanup so repeated shutdown is idempotent and attempted backends are not closed twice.
- Preserve the first backend cleanup failure as the primary thrown failure and attach subsequent cleanup failures as suppressed exceptions. RuntimeExceptions and fatal Errors must retain their original type.
- Emit one `gguf.model.unload` lifecycle scope per backend when execution observation is enabled; one failed unload must not suppress later unload attempts or their events.
- Preserve the direct no-op observer path while applying the same all-backends cleanup guarantee.
- Test multiple backends, a failure before a successful close, lifecycle terminal outcomes, repeated close, and no-op observer behavior.
- Reject blank model IDs and duplicate registrations before provider selection/creation. A load must never overwrite an existing backend implicitly; callers must explicitly unload the existing model before registering another backend under that ID.
- Test that a duplicate load does not create a provider backend, emit a load lifecycle scope, replace or close the existing backend, or prevent the original backend from remaining usable.

### 19.4 Backend facade size and responsibility boundaries

- Backend implementations may expose a broad operation surface because they implement a shared backend contract; that is not permission for one concrete backend class to own every numerical algorithm, storage detail, validation path, kernel dispatch rule and execution policy.
- Keep a backend implementation as the composition/facade point for backend identity, capabilities, lifecycle, storage allocation and delegation. Extract cohesive operation families and kernel responsibilities when they have independent reasons to change or can be tested meaningfully in isolation.
- Before extracting code, inventory existing helpers, operation contracts, callers, tests, storage ownership and failure cleanup. Reuse existing boundaries; do not create duplicate kernels, validators or speculative one-class-per-method hierarchies.
- Keep numerical kernels separate from tensor-level semantics and output-storage lifecycle. Keep storage/layout access centralized and preserve contiguous, strided and offset tensor behavior.
- Prefer package-private composition over new public SPIs. Introduce an interface only for a demonstrated extension point, multiple real implementations or a valuable stable test seam.
- Perform structural extraction independently from numerical optimization. Each extraction must preserve shape/dtype/error semantics, precision, resource ownership, release-on-failure behavior and backend conformance tests.
- Apply these rules to every backend (CPU, Metal, CUDA, Vulkan, OpenCL, HAT and future providers); do not make the public tensor API depend on a concrete backend implementation.


## GGUF backend ownership and draining requirements

- A registered GGUF backend must be represented by a registration owner, not exposed directly from the engine registry.
- Every operation that can call a backend (synchronous/asynchronous inference, streaming inference, and embedding) must acquire a backend-use lease before invoking provider code.
- Streaming and embedding leases begin on subscription, remain held through completion/failure/cancellation, and are released exactly once on every terminal path, including synchronous supplier failures.
- Unload and engine shutdown must detach registrations before invoking provider cleanup. Detachment rejects new work immediately; it must not close a backend while any lease remains active.
- Backend close is attempted exactly once, immediately when an unused registration retires or when its final lease is released. Do not block shutdown waiting indefinitely for long-lived streams.
- Keep registration synchronization separate from provider code: never invoke backend close while holding the registration monitor.
- Preserve close failures. Immediate shutdown should attempt cleanup for every retired registration and aggregate failures; deferred close failures must remain visible to the operation releasing the final lease and must not corrupt lease accounting.
- Do not introduce ThreadLocal ownership, hidden background cleanup threads, or serving-layer dependencies into the GGUF API.
- Add race tests for inference versus unload/shutdown, plus reactive completion, failure and cancellation paths whenever lease handling changes.


## SafeTensors mapped-resource ownership and cache leases

- A SafeTensors cache entry owns one resource-lifetime reference; a returned bare `SafetensorLoadResult` is not a caller lease and must not be used where concurrent eviction, invalidation or shutdown can occur.
- New cache consumers must acquire a closeable cache lease and hold it for the complete lifetime of every tensor view or memory segment they use. Close the lease exactly once with try-with-resources or an equivalent structured scope.
- Cache eviction, explicit invalidation, TTL expiry and application shutdown must retire only the cache owner's reference. They must not invalidate tensor memory while caller leases remain active.
- When the cache is disabled, the returned lease must still own the loaded result and release it on close; do not create an untracked result lifetime.
- Keep the legacy bare-result API only for compatibility. Mark it deprecated, document its concurrent-eviction limitation and do not introduce new internal consumers.
- Keep resource cleanup outside the cache monitor. Cache synchronization protects lookup, LRU ordering and owner detachment only; it must not be held while mapped arenas are released.
- Record close metrics only when the underlying mapped resources are physically released, not merely when the cache entry is retired.
- Add regression tests for eviction, invalidation, shutdown and disabled-cache behavior with active leases. Verify tensor reads remain valid until final lease release and fail after physical close.


## Audio and speech capability rules

- Treat audio and speech as independently consumable computational capabilities, not as serving endpoints.
- Keep audio data contracts model-neutral. ASR/STT and TTS are separate capabilities with separate request/result contracts; ASR and STT are terminology aliases, not separate implementations.
- Keep codec handling, resampling, channel mixing, VAD, feature extraction, tokenization and model-specific preprocessing in cohesive modules with explicit ownership. Do not duplicate these implementations inside each model family.
- Model implementations may depend on stable audio/speech SPIs; SPIs must never depend on model implementations, AQLI, HTTP frameworks, codecs, native runtimes or accelerator SDKs.
- Define ownership, borrowing, aliasing, mutability and lifetime for every audio/tensor/native-memory boundary. A borrowed view must not outlive its owner; closeable outputs must document who closes them.
- Keep portable pure-Java reference implementations available where practical. Native/FFM and hardware-specific audio paths are optional implementations, not mandatory dependencies.
- Do not claim a speech model is executable because its family metadata, checkpoint inspector, tokenizer or audio frontend exists. Capability maturity must distinguish metadata recognition, preprocessing, model execution, validated inference and optimized inference.
- Keep streaming lifecycle, cancellation, backpressure, batching and serving policy explicit. AQLI owns serving orchestration and client-facing serving behavior; Aljabr owns reusable computational/session primitives only where they are genuinely model- or provider-independent.
- Reuse existing Whisper, SpeechT5, Bark, Qwen-Audio and multimodal audio work after inspecting dependencies and tests. Do not create parallel abstractions or move code merely to match a proposed directory diagram.
- Speech APIs must remain Java-native and must not require Python, PyTorch or LibTorch.


### 19.5 Reusable audio processing boundaries

- Keep generic PCM transformations in the reusable audio engine, not copied into each model frontend. Start with demonstrated shared operations such as channel mixing and sample-rate conversion.
- Audio transforms must state input/output format, frame-count behavior, normalization/clipping policy, numerical limitations and ownership. Inputs remain caller-owned; newly allocated outputs are caller-owned and closeable.
- Preserve channels and channel layout for per-channel transforms. A downmix must declare its mixing policy; do not silently reinterpret multichannel layouts.
- Keep model-specific frontend semantics (for example Whisper's exact FFT, Mel filter bank, chunk geometry and log normalization) in the model module unless multiple real consumers demonstrate identical semantics.
- Add deterministic tests for impulse/constant/sine inputs, frame counts, channel preservation, non-finite samples, edge behavior and same-rate/no-op paths. Do not claim DSP parity without numerical reference fixtures.
- Keep the portable Java implementation dependency-light. Optimized Vector API, FFM or hardware paths are optional providers with conformance tests against the reference behavior.


### 19.6 Model-specific PCM reference semantics

- Reuse the shared PCM mixer and resampler when a model frontend has the same underlying operation, but preserve its published numerical choices explicitly.
- Downmix clipping policy must be explicit: preserve input amplitudes or clamp each channel sample to the normalized PCM range. Do not silently change the policy during extraction.
- Resampling options must identify the window function and cutoff margin. The default reference path is not automatically equivalent to every model's reference frontend.
- When extracting a model-local DSP implementation, add deterministic numerical reference fixtures before deleting the old implementation. Verify the shared implementation against those fixtures, including boundary samples.
- Keep FFT, Mel filter bank, framing, masks, model token-budget truncation and model-specific normalization in the model frontend unless shared numerical semantics are demonstrated.


## Qwen3 shared decoder implementation boundaries

- Keep the Qwen3 text decoder implementation in the shared Qwen model capability, not duplicated in Qwen3-ASR, Qwen-VL, or other task-specific model modules.
- Reuse the existing GroupedQueryAttention, RotaryEmbedding, tensor rmsNorm, backend attention kernels and format-neutral KV-cache contracts. Do not introduce model-local copies of these primitives.
- Keep checkpoint mapping storage-neutral in model modules; Safetensors/GGUF adapters translate source tensor names to the shared decoder parameter contract.
- Qwen3 decoder layers must preserve GQA geometry: Q uses query_heads * head_dim; K/V use key_value_heads * head_dim; require query-head divisibility by KV-head count.
- Apply Q/K per-head RMSNorm before split-half (NeoX) RoPE. Values are not rotary-transformed. Apply causal attention, output projection, residual, post-attention RMSNorm and SwiGLU in the model-defined order.
- Document position-ID layout, cache visibility, tensor ownership and cleanup. A decoder block must not silently own request scheduling, KV-cache commit/eviction, tokenization, prompt formatting, generation stopping or serving lifecycle.
- Retain checkpoint tensor storage explicitly when a model layer outlives its source checkpoint/parameter set. Borrowed source handles remain caller-owned; the model releases only its retained handles.
- Keep model-family metadata adapters separate from executable model layers. A descriptor or checkpoint mapper is not evidence of executable inference.
- Test GQA with unequal Q/KV head counts, RoPE positions, numerical residual behavior, parameter shape validation, backend compatibility and retained-storage lifetime. Use an independent reference for numerical parity before claiming model-level correctness.
## External audio codec boundary

- Keep Aljabr's audio SPI and audio core focused on model-facing PCM representation and computational transforms. Do not implement container parsing, media encoding/decoding, codec registries, or general-purpose PCM sample-format codecs when an independent provider owns those responsibilities.
- Suling (`andalus-ai/suling`) is the preferred independent Java media/codec integration target. Integrate it through an optional adapter module only after artifact publication and compatibility coordinates are stable; never add it as a dependency of the audio SPI, audio core, or model modules.
- Do not duplicate WAV/FLAC/FFmpeg/MP3/Opus/AAC implementations in Aljabr. Provider PCM must cross into Aljabr through an explicit copy/borrow/lifetime boundary. Aljabr owns resampling/channel transforms and model-specific feature extraction only where those are computational model inputs, not codec/container operations.
- A model must accept caller-supplied PCM even when no codec provider is installed. Codec availability must not determine whether the model capability can be embedded or tested.

## Structured multimodal documents and SVG

- Reuse the existing `DOCUMENT` modality and `MultimodalContent` payload contract for SVG and other structured documents. Do not add a modality enum value for each document format.
- Preserve original model-generated source bytes. Parsing, validation, normalization, rendering and decoding are separate operations; never silently rewrite the source during inspection.
- Keep format inspection dependency-light and non-executing. The optional SVG core uses bounded JDK StAX parsing with DTDs, external entities and external resolution disabled.
- Apply explicit resource limits to untrusted structured output: input size, nesting depth, element count, attribute count and attribute/text lengths. Report active content and external references; do not execute scripts, event handlers, CSS imports or remote resources.
- Keep renderers as optional adapters. JSVG may be used for static Java2D rendering behind the Aljabr SVG adapter; do not make AWT, JavaFX, Batik, a browser or a renderer a dependency of the structured-document core.
- Qwen-style extension elements such as `cosine` and `band` are structured payloads, not SVG rendering instructions. Aljabr's optional CodeAudio parser owns bounded XML parsing and immutable q9 format data only. Suling (`andalus-ai/suling`) owns scalar audio synthesis and PCM output; keep the dependency direction one-way and never make Aljabr depend on Suling in its core. Suling's current main-component decoder rejects band-bearing documents until the background-noise PRNG/seed and complete band synthesis behavior can be verified. Do not silently omit that component or claim full CodeAudio playback.
- Rendering, animation playback, audio playback and UI belong to downstream presentation applications. AQLI transports/streams documents; it does not own rendering or DSP semantics.


## Execution planning and external implementation references

Use [the jitNN comparison and Aljabr execution direction](docs/architecture/JITNN_COMPARISON_AND_ALJABR_DIRECTION.md) when evaluating graph execution, fusion, device residency, plan caching, kernel specialization, or accelerator integration.

- Treat external projects as engineering references, not architectural authorities. Adopt a technique only when it fits Aljabr's public semantics, provider contracts, dependency boundaries, and validated workloads.
- Before adding graph/compiler/execution abstractions, inspect and reuse the existing tensor lazy DAG, `GraphOptimizer`, graph-materialization leases, `ExecutionHandle`, backend queues, allocators, and diagnostics. Do not create parallel ownership, scheduling, graph, or provider systems.
- Keep tensor expression graphs, asynchronous operation dependency graphs, and provider execution plans as distinct layers with explicit adapters and separate lifecycle responsibilities.
- A lazy graph evaluator or graph rewrite pass is not automatically a compiled backend task-graph runtime. Describe only the behavior demonstrated by current code and tests.
- Plan caching, graph lowering, fusion, buffer reuse, device residency, and autotuning require correctness, resource-lifetime, cache-key/invalidation, provider-conformance, and benchmark evidence before default enablement.
- Keep TornadoVM and other accelerator runtimes optional behind justified provider/adapter boundaries. They must not define Aljabr's public API or become mandatory for core/CPU consumers.
- Preserve the current JDK compatibility policy. Do not promote JDK 28, preview features, Vector API flags, or native access to the global baseline until the documented toolchain and CI gates pass.
