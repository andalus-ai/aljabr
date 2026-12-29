# Reproducible JMH baselines

A JMH JSON file is a measurement, not a complete benchmark record. Keep a
provenance sidecar with each result so comparisons can be restricted to
compatible machines, runtimes, backends, and benchmark configurations.

## Capture a baseline and sidecar together

Use the runner to execute a supported JMH task, write its JSON result, and
capture the matching provenance sidecar in one command:

```bash
bash scripts/perf/run-jmh-baseline.sh \
  --task :plugins:ml:aljabr-linear-algebra:jmh \
  --backend cpu \
  --device "Apple M4" \
  --output build/baselines/svd-apple-m4.json \
  --jmh-arg '.*SingularValueDecompositionBenchmark.factorWithDiagnostics

The sidecar records the SHA-256 of the exact result, Git commit and working-tree
state, host OS and architecture, processor string and logical CPU count, Java
runtime identity, Gradle version when available, backend/device identity, and
per-benchmark mode, parameters, threads, forks, warmup/measurement settings,
JVM identity, and JVM arguments when present in JMH's result entries.

The script requires a readable non-empty JMH JSON result, a Git checkout, and
Java on PATH. Gradle version capture is best-effort. It does not modify the
JMH result. Keep the JSON and sidecar together; recapture metadata if the
result file changes because the recorded hash will no longer match.

## Comparison policy

Do not compare results solely because benchmark names and parameters match.
Treat host/device, backend, Java runtime, JVM arguments, JMH mode, threads,
forks, warmup, and measurement configuration as part of benchmark identity.
Maintain separate baselines for materially different machines and backends.
Do not use a laptop result as a CI regression gate for a different runner class.
Only enable a threshold gate after the same controlled runner, runtime, and
benchmark configuration demonstrate acceptable variance across repeated runs.

The `check-jmh-regression.py` checker consumes provenance sidecars automatically
when both default sidecars are present. Use `--require-provenance` to make their
presence mandatory, or pass explicit paths with `--baseline-meta` and
`--current-meta`.

When sidecars are used, the checker verifies the schema version and SHA-256 of
each exact JMH JSON file, requires matching backend/device, host OS/architecture,
and Java runtime version, and verifies that each sidecar contains exactly one
configuration entry for every JMH result. It fails closed when required
benchmark settings (threads, forks, warmup iterations, measurement iterations)
are missing or differ. It does not normalize away environmental differences:
keep separate baselines for different devices, operating systems, architectures,
Java versions, and backends.

Example:

```bash
python3 scripts/perf/check-jmh-regression.py \
  baseline.json current.json --require-provenance --max-regression 0.10
``

If either sidecar is absent and provenance is not explicitly required, the
checker retains its legacy benchmark-only comparison mode. Do not use that mode
for a release or CI performance gate.
 \
  --jmh-arg '-p' \
  --jmh-arg 'shape=tall,dimension=256,spectrum=random'
```

The runner appends `-rf json` and `-rff` automatically. When no
`--jmh-arg` values are supplied, it uses a conservative fixed default of one
fork, three warmup iterations, five measurement iterations, and one-second
warmup/measurement durations. Supply explicit `--jmh-arg` values for controlled
benchmark matrices. The CPU backend and linear-algebra JMH Gradle tasks both
accept the shared `-PjmhArgs` property.

The task must be one of the supported JMH tasks. Each argument is passed as a
single token; arguments and output paths currently must not contain whitespace.
The runner does not silently choose a backend or device label: both are
required from the operator. It writes the JMH JSON first, then captures the
sidecar; if metadata capture fails, the JSON remains available but is not a
complete baseline.

For an already-existing JMH JSON result, the lower-level command remains
available:

```bash
python3 scripts/perf/capture-jmh-metadata.py build/jmh-result.json \
  --backend cpu \
  --device "Apple M4"
```

This writes `build/jmh-result.metadata.json` by default. Use a precise device
label consistently. For Metal, use `--backend metal --device "Apple M4 GPU"`.

The sidecar records the SHA-256 of the exact result, Git commit and working-tree
state, host OS and architecture, processor string and logical CPU count, Java
runtime identity, Gradle version when available, backend/device identity, and
per-benchmark mode, parameters, threads, forks, warmup/measurement settings,
JVM identity, and JVM arguments when present in JMH's result entries.

The script requires a readable non-empty JMH JSON result, a Git checkout, and
Java on PATH. Gradle version capture is best-effort. It does not modify the
JMH result. Keep the JSON and sidecar together; recapture metadata if the
result file changes because the recorded hash will no longer match.

## Comparison policy

Do not compare results solely because benchmark names and parameters match.
Treat host/device, backend, Java runtime, JVM arguments, JMH mode, threads,
forks, warmup, and measurement configuration as part of benchmark identity.
Maintain separate baselines for materially different machines and backends.
Do not use a laptop result as a CI regression gate for a different runner class.
Only enable a threshold gate after the same controlled runner, runtime, and
benchmark configuration demonstrate acceptable variance across repeated runs.

The `check-jmh-regression.py` checker consumes provenance sidecars automatically
when both default sidecars are present. Use `--require-provenance` to make their
presence mandatory, or pass explicit paths with `--baseline-meta` and
`--current-meta`.

When sidecars are used, the checker verifies the schema version and SHA-256 of
each exact JMH JSON file, requires matching backend/device, host OS/architecture,
and Java runtime version, and verifies that each sidecar contains exactly one
configuration entry for every JMH result. It fails closed when required
benchmark settings (threads, forks, warmup iterations, measurement iterations)
are missing or differ. It does not normalize away environmental differences:
keep separate baselines for different devices, operating systems, architectures,
Java versions, and backends.

Example:

```bash
python3 scripts/perf/check-jmh-regression.py \
  baseline.json current.json --require-provenance --max-regression 0.10
``

If either sidecar is absent and provenance is not explicitly required, the
checker retains its legacy benchmark-only comparison mode. Do not use that mode
for a release or CI performance gate.
