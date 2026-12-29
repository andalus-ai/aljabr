# Reproducible JMH baselines

A JMH JSON file is a measurement, not a complete benchmark record. Keep a
provenance sidecar with each result so comparisons can be restricted to
compatible machines, runtimes, backends, and benchmark configurations.

## Capture a sidecar

Run from the Aljabr checkout after producing a JMH JSON result:

```bash
python3 scripts/perf/capture-jmh-metadata.py build/jmh-result.json \
  --backend cpu \
  --device "Apple M4"
```

This writes `build/jmh-result.metadata.json` by default. Use a precise device
label consistently. For Metal, for example, use
`--backend metal --device "Apple M4 GPU"`.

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

The existing `check-jmh-regression.py` validates benchmark/mode/unit consistency
but does not yet consume provenance sidecars. Until compatibility validation is
added, inspect both sidecars and confirm environments match before treating a
comparison as a regression.
