# Backend Numerical Validation

Backend correctness is validated against independent references, not by comparing
one optimized backend with another optimized backend.

## Current coverage

| Backend | Repository implementation | Validation status |
| --- | --- | --- |
| CPU / Java Vector API | `:backend:cpu:aljabr-backend-cpu`; pointwise kernels use `FloatVector.SPECIES_PREFERRED` | Scalar-reference checks for add, subtract, multiply, divide, and blocked matrix multiplication are in `CpuSimdNumericalConsistencyTest`. |
| Metal | `:backend:metal:aljabr-backend-metal` | Has provider, storage, validation, and native-smoke tests. Native execution still requires a supported Apple Silicon/macOS environment; CPU fallback tests are not evidence of Metal kernel execution. |
| CUDA | `:backend:cuda:aljabr-backend-cuda` | Has provider/backend tests. Hardware execution requires a supported CUDA environment; fallback tests are not evidence of GPU kernel execution. |
| HAT | `:backend:hat:aljabr-backend-hat` | Optional Babylon JDK module; excluded from the default build and requires explicit opt-in plus its separate JDK. |
| ROCm / DirectML / Blackwell | Optional or legacy module paths | Do not report as validated by the CPU suite. Build inclusion and runtime support are separate questions. |

This table describes repository presence and test scope, not a claim that every
provider is available or has passed on the current machine.

## CPU SIMD reference checks

The CPU suite exercises lengths immediately below, at, and above the preferred
Vector API lane count, plus a longer tail case. It compares pointwise operations
with scalar Java arithmetic and compares blocked matrix multiplication with an
independent double-accumulating scalar implementation.

The tests use fixed random seeds and combined absolute/relative tolerances.
Matrix multiplication includes dimensions that cross the implementation's
blocking boundaries, so both vector tails and block tails are exercised.

Run the focused suite with:

```bash
./gradlew :backend:cpu:aljabr-backend-cpu:test --tests '*CpuSimdNumericalConsistencyTest'
```

## Hardware validation rules

- A provider fallback is not a hardware-backend pass.
- A provider being discoverable is not proof that an operation executed natively.
- Hardware tests must record the actual provider/device and whether the tested
  operation used a native kernel or fallback.
- Unsupported hardware is reported as skipped/not available, never as passed.
- Cross-backend comparisons supplement independent references; they do not
  replace them.
- Correctness tests remain separate from performance benchmarks.
