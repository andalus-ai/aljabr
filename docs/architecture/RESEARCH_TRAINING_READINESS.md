# Research and Training Readiness

**Audit refresh:** 2027-01-02  
**Scope:** current `main` source layout and the January 1, 2027 CI diagnostic artifact.  
**Purpose:** record what is implemented, what the available tests demonstrate, and what remains unverified. This is not a blanket production-readiness certification.

## Ownership boundaries

- **Aljabr:** tensors, eager autograd, differentiable operators, neural-network parameters/modules, optimizer algorithms, numerical validation and reusable training primitives.
- **Tafkir:** higher-level training orchestration, dataset pipelines, fine-tuning/adaptation workflows and experiment orchestration built on Aljabr.
- **AQLI:** inference and serving. Ordinary inference must not require training-only modules or Tafkir.
- **Andalus / Wayang:** application, agent and enterprise workflow orchestration.

Aljabr remains independently usable as a JVM library. It must not depend on AQLI or require Tafkir for foundational computation.

## Current source state

### 1. Autograd ownership and build visibility

The canonical eager reverse-mode engine is in `aljabr-tensor`, not in a parallel legacy graph implementation. `DefaultTensor` records operations through `GraphNode` and `OperationBackwardFunctions`, and delegates reverse execution to `GraphExecutor`. `AutogradContext` in the tensor module provides a thread-local recording-pause scope so VJP calculations do not recursively record themselves.

The `aljabr-autograd` module is a convenience facade over that engine. Its README explicitly says that it must not duplicate graph traversal or derivative formulas. The optional `aljabr-autograd-nn` module supplies NN-oriented differentiable adapters.

The root Gradle settings discover projects under `plugins`; the default exclusion is the legacy `plugins/ml/autograd` integration path, controlled by `withAutograd`. This is distinct from the current `plugins/ml/aljabr-autograd` facade and `plugins/ml/aljabr-autograd-nn` adapter. Do not describe all autograd as excluded from the default build.

**Assessment:** the current ownership direction is coherent and avoids a second autograd engine. Continue to put operator semantics and VJPs in `aljabr-tensor`; keep facade modules thin.

### 2. Gradient correctness evidence

The January 1 CI diagnostic artifact contains tests for:
- central finite-difference/directional-derivative validation in `aljabr-autograd`;
- finite-difference validation for losses, normalization, linear layers, SwiGLU and transformer components in `aljabr-autograd-nn`;
- attention masking and advanced attention gradient behavior;
- CPU/Metal autograd parity for selected differentiable components;
- autograd context lifecycle, leaf registration and double-backward rejection.

The source-level finite-difference tests cover elementwise operations, activations, matrix multiplication, transpose, bias broadcasting, fan-out, reductions and scalar operations. These are useful independent checks, not proof that every Tensor operation or every backend has complete VJP coverage.

**Remaining gates:**
- maintain an explicit operation-to-VJP support inventory;
- ensure unsupported backward operations fail explicitly rather than silently returning incomplete gradients;
- expand gradient checks to boundary values, broadcast edge cases, repeated-index accumulation, non-contiguous layouts and supported dtypes;
- test graph release and failure paths under repeated forward/backward workloads.

### 3. Optimizer implementation state

The current `aljabr-optim` API accepts named `Parameter` handles and caller-supplied gradients. The optimizer contract states that implementations replace parameter tensor values through `Parameter.updateTensor`.

Current `SGD` computes updates for trainable parameters, validates gradient compatibility before publishing changes, and pauses autograd recording during optimizer arithmetic. `AdamW` implements first/second moments, bias correction, decoupled weight decay, parameter-replacement detection, reset/close lifecycle and staged updates before optimizer-state commit.

The test suite includes checks for:
- SGD and AdamW parameter updates;
- hyperparameter validation;
- frozen parameters and missing gradients;
- validation-before-mutation when one gradient is invalid;
- AdamW scalar reference behavior, bias correction and decoupled weight decay;
- optimizer reset and state reset after parameter replacement;
- repeated forward/backward/optimizer steps;
- a differentiable linear + SGD integration path.

**Assessment:** the earlier claim that current SGD/AdamW contain no-op paths is stale and must not be repeated. The current implementation is materially more complete. The API is still a low-level optimizer contract; callers remain responsible for gradient production, accumulation policy, clipping/scaling policy and training-loop orchestration.

### 4. End-to-end training evidence and limitation

`MiniTransformerTrainingTest` exercises a deterministic CPU causal Transformer-style block with embedding, RMSNorm, masked multi-head attention, residuals, SwiGLU, an LM head, cross-entropy and backward propagation. It asserts finite loss/gradients and a material loss reduction.

Important limitation: that smoke test updates its local parameter arrays directly from gradients. It demonstrates a differentiable model path and loss reduction, but it does **not** prove a complete module-registered Transformer training workflow using Aljabr's `Parameter` and optimizer APIs. The separate linear integration test exercises the optimizer-backed path, but it is not a full Transformer training acceptance test.

**Next implementation gate:** add a deterministic optimizer-backed model training test using registered parameters and the public optimizer API. It should assert loss reduction, finite parameters/gradients, stable parameter registration after updates, and cleanup on both success and failure. Keep this as a test/example, not a new training orchestration framework.

## CI evidence and interpretation

The January 1, 2027 Aljabr CI diagnostic artifact contains **4,201 tests across 822 XML test reports: 0 failures, 0 errors and 14 skipped**. This is evidence for the jobs and environments represented by that run only; it is not proof of all optional modules, all accelerator devices, all supported operating systems or release packaging.

The japicmp CLI invocation was corrected in PR #7 from the unsupported `--access-modifier public` form to `-a public`. Its PR CI run completed successfully. The resulting report artifact now executes all eight configured comparisons and reports no incompatible changes for those comparisons.

That report is in **report mode**, compares baseline `0.2.0-alpha.2` against candidate `0.1.0-SNAPSHOT`, and sets `ignore all missing classes`. Therefore:
- it confirms the comparison command now runs;
- it reports no incompatibilities among the compared public API elements under those settings;
- it does not establish strict release compatibility for missing/excluded classes;
- it does not resolve the version-ordering/policy mismatch;
- it must not be described as a strict compatibility gate until the baseline, candidate version policy, missing-class handling and failure mode are corrected.

## Prioritized next steps

1. **Optimizer-backed model acceptance test:** add a deterministic end-to-end training test that uses registered `Parameter` objects and a public optimizer, not manually maintained parameter arrays.
2. **Autograd support inventory:** document which operations have VJPs per backend and which are intentionally forward-only.
3. **Lifecycle stress tests:** repeated graph construction/backward/close, exception cleanup, retained intermediate tensors and optimizer state reset.
4. **Backend parity:** expand CPU reference comparisons to every operation/backend combination that is claimed as supported; keep hardware-specific evidence separate from CPU CI.
5. **Numerical policy:** define behavior for non-finite gradients, gradient clipping/scaling integration and optimizer update overflow without silently corrupting parameters.
6. **Compatibility release gate:** align baseline and candidate version policy; stop ignoring missing classes by default for release mode; fail when comparison execution is incomplete; distinguish tool/configuration errors from actual API changes.
7. **Documentation maintenance:** update this document whenever module ownership, build inclusion or validation claims change. Do not preserve obsolete findings after their source has been repaired.

## Acceptance criteria for a production training claim

- The default supported build compiles the canonical tensor/autograd/NN/optimizer path.
- Supported VJPs have independent numerical checks and explicit unsupported-operation behavior.
- A registered-parameter model trains end-to-end through the public optimizer API with deterministic convergence assertions.
- Repeated forward/backward/optimizer cycles have bounded, documented resource ownership and cleanup behavior.
- CPU is the numerical reference; accelerator parity is demonstrated per supported operation and device.
- Non-finite values, unsupported dtype/device combinations and invalid gradients have explicit behavior.
- API compatibility is checked against a valid released baseline with strict missing-class and failure policies.
- Documentation distinguishes source presence, test evidence, hardware validation and released-artifact evidence.

## Non-goals

This audit does not prescribe a second autograd engine, a new optimizer abstraction, a new training workflow framework inside Aljabr, or a mass package/module rewrite. Existing behavior is migrated only after source, compatibility, lifecycle and test evidence justify it.
