# Versioned JMH baselines

This directory stores reviewed, machine-specific JMH reference measurements.
Each result JSON must remain paired with its provenance sidecar. The registry
is the index; it does not replace the full JMH result or metadata.

## Current baselines

| ID | Status | Benchmark | Configuration | Result |
|---|---|---|---|---:|
| `svd-apple-m4-cpu-tall-256-random` | Provisional | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / random (`-f 1`, dirty tree) | 464.401 ms/op |
| `svd-apple-m4-cpu-tall-256-random-f2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / random (`-f 2 -w 2s -r 2s`, clean `923d09c5f`) | 463.732 ± 12.125 ms/op |
| `svd-apple-m4-cpu-tall-256-rank-deficient-f2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / rank-deficient (`-f 2 -w 2s -r 2s`, clean `923d09c5f`) | 700.748 ± 7.581 ms/op |
| `svd-apple-m4-cpu-tall-256-graded-f2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / graded (`-f 2 -w 2s -r 2s`, clean `4d8778a00`) | 1007.381 ± 32.170 ms/op |
| `svd-apple-m4-cpu-tall-256-ill-conditioned-f2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / ill-conditioned (`-f 2 -w 2s -r 2s`, clean `4d8778a00`) | 1414.124 ± 146.657 ms/op |
| `cpu-flash-attention-r2-apple-m4-s512-d64-t4` | Accepted | `CpuFlashAttentionRankTwoBenchmark.rankTwoFlashAttention` | Apple M4 / CPU / S=512 / D=64 / T=4 (`-f 2 -w 1s -r 1s -prof gc`, clean `aa19cb94c`) | 444.261 ± 20.814 ops/s (147008 B/op) |
| `svd-apple-m4-cpu-tall-256-random-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / random (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 180.235 ± 3.144 ms/op |
| `svd-apple-m4-cpu-tall-256-rank-deficient-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / rank-deficient (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 291.623 ± 3.441 ms/op |
| `svd-apple-m4-cpu-tall-256-graded-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / graded (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 318.851 ± 6.695 ms/op |
| `svd-apple-m4-cpu-tall-256-ill-conditioned-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / tall / 256 / ill-conditioned (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 382.379 ± 4.785 ms/op |
| `svd-apple-m4-cpu-wide-256-random-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / wide / 256 / random (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 181.987 ± 4.239 ms/op |
| `svd-apple-m4-cpu-square-256-random-v2` | Accepted | SVD `factorWithDiagnostics` | Apple M4 / CPU / square / 256 / random (`-f 2 -w 1s -r 1s`, clean `c0795e0b6`) | 98.437 ± 1.716 ms/op |
| `cpu-attention-r4-sdpa-apple-m4-h8-s256-d64` | Accepted | `CpuAttentionBenchmark.scaledDotProductAttention` | Apple M4 / CPU / H=8 / S=256 / D=64 (`-f 2 -w 1s -r 1s -prof gc`, clean `b5c6b1bf6`) | 76.225 ± 12.205 ops/s (5661 B/op) |
| `cpu-attention-r4-causal-apple-m4-h8-s256-d64` | Accepted | `CpuAttentionBenchmark.causalAttention` | Apple M4 / CPU / H=8 / S=256 / D=64 (`-f 2 -w 1s -r 1s -prof gc`, clean `b5c6b1bf6`) | 162.481 ± 8.052 ops/s (5610 B/op) |
| `cpu-kvcache-attn-apple-m4-s512-d64-heap` | Accepted | `CpuKVCacheStreamingAttentionBenchmark.streamingAttention` | Apple M4 / CPU / S=512 / D=64 / heap (`-f 2 -w 1s -r 1s -prof gc`, clean `b5c6b1bf6`) | 7558.014 ± 401.708 ops/s (2.10 MB/op) |
| `cpu-kvcache-attn-apple-m4-s512-d64-block-compressed` | Accepted | `CpuKVCacheStreamingAttentionBenchmark.streamingAttention` | Apple M4 / CPU / S=512 / D=64 / block-compressed (`-f 2 -w 1s -r 1s -prof gc`, clean `b5c6b1bf6`) | 41.113 ± 0.590 ops/s (16.62 MB/op) |
| `cpu-kvcache-attn-apple-m4-s512-d64-heap-v2` | Accepted | `CpuKVCacheStreamingAttentionBenchmark.streamingAttention` | Apple M4 / CPU / S=512 / D=64 / heap zero-copy (`-f 2 -w 1s -r 1s -prof gc`, clean `6cb7c72e0`) | 20063.042 ± 387.823 ops/s (846 B/op) |
| `cpu-kvcache-attn-apple-m4-s512-d64-block-compressed-v2` | Accepted | `CpuKVCacheStreamingAttentionBenchmark.streamingAttention` | Apple M4 / CPU / S=512 / D=64 / block-compressed v2 (`-f 2 -w 1s -r 1s -prof gc`, clean `dc251195b`) | 89.664 ± 0.811 ops/s (12.10 MB/op) |

The full measurement reports a score error of 26.175 ms/op and a confidence
interval of 438.225–490.576 ms/op. See the JSON for raw measurement iterations
and secondary metrics.

## Why this entry is provisional

The captured sidecar identifies source commit
`30d9b8b335c4c2c362f80d351f80bc0a8948bf4f`, but records
`source.workingTreeClean=false`. The JMH result file's SHA-256 matches the value recorded in its sidecar.
The source state was not clean at capture time.
Do not use this entry as a release gate or claim it represents a clean,
reproducible source snapshot.

Promote it only after rerunning the same benchmark from a clean checkout,
capturing a new sidecar, verifying the exact result hash, and reviewing
repeat-run variance. Keep the original provisional entry available for history
rather than silently replacing its measurement.

## Directory layout

- `registry.json`: machine-readable inventory and benchmark identity.
- `apple-m4-cpu/*.json`: raw JMH result and its `.metadata.json` sidecar.

## Capture and compare

Run the repository's baseline runner from the checkout root. For this exact
configuration, use separate `-p` arguments for each parameter:

```bash
bash scripts/perf/run-jmh-baseline.sh \
  --task :plugins:ml:aljabr-linear-algebra:jmh \
  --backend cpu \
  --device "Apple M4" \
  --output build/baselines/svd-apple-m4-tall-256-random.json \
  --jmh-arg '.*SingularValueDecompositionBenchmark.factorWithDiagnostics$' \
  --jmh-arg '-p' --jmh-arg 'shape=tall' \
  --jmh-arg '-p' --jmh-arg 'dimension=256' \
  --jmh-arg '-p' --jmh-arg 'spectrum=random'
```

Compare a new result with a selected baseline using the regression checker and
require provenance:

```bash
python3 scripts/perf/check-jmh-regression.py \
  benchmarks/baselines/apple-m4-cpu/svd-apple-m4-tall-256-random.json \
  build/baselines/svd-apple-m4-tall-256-random.json \
  --baseline-meta benchmarks/baselines/apple-m4-cpu/svd-apple-m4-tall-256-random.metadata.json \
  --current-meta build/baselines/svd-apple-m4-tall-256-random.metadata.json \
  --require-provenance
```

The checker requires compatible backend/device, host OS/architecture, Java
version, benchmark configuration, and matching result hashes. A baseline is
specific to its machine and runtime; do not compare an Apple M4 laptop result
against a different CI runner or backend.

## Promotion policy

Before promoting a provisional baseline:

1. Capture from a clean Git working tree and record the exact source commit.
2. Keep JDK, JVM arguments, Gradle/JMH settings, backend, device, and benchmark
   parameters fixed.
3. Capture multiple independent runs to estimate normal variance.
4. Review the raw JMH results and provenance sidecars.
5. Update `registry.json` only after review. Do not enable an automated CI
   threshold merely because a baseline has been registered.

These baselines are reference data, not ordinary test fixtures. CI should not
rewrite them, and shared hosted runners should not enforce laptop-specific
performance thresholds.
