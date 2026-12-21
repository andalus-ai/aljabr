# CPU Attention Benchmarking

This guide describes the end-to-end CPU attention benchmarks in
`backend/cpu/aljabr-backend-cpu/src/jmh/java/tech/kayys/aljabr/backend/cpu`.
They are complementary workloads, not interchangeable implementations of one
identical benchmark.

## Benchmark coverage

| Benchmark | Entry point and workload | Parameters | Included in measured operation |
|---|---|---|---|
| `CpuAttentionBenchmark` | Rank-4 scaled dot-product attention through `CpuBackend.attention` | batch-head count 1/8; sequence length 64/256/1024; head dimension 64/80/96/128 | Backend operation, output allocation; separate unmasked, additive-mask, causal, and causal-plus-mask methods |
| `CpuFlashAttentionRankTwoBenchmark` | Rank-2 FlashAttention through `FlashAttentionCpu.forward` | sequence length 128/512/1024; head dimension 64/128; worker count 1/4 | Tensor layout access, output allocation, query-block scheduling, worker execution |
| `CpuKVCacheStreamingAttentionBenchmark` | One causal query through `CpuKVCacheStreamingAttention.compute` over a populated cache session | sequence length 128/512/1024; head dimension 64/128; heap/block-compressed storage | Session validation, cache reads, block decoding when supported, GQA head mapping, online softmax, output allocation |

All three classes use JMH throughput mode (operations/second), five one-second
warmup iterations, eight one-second measurement iterations, and two forks.
Inputs are prepared in trial setup and reused; output allocation is part of the
measured operation. The KV-cache benchmark populates and commits the cache
outside the measured method.

## Running

Run all CPU JMH benchmarks:

```bash
./gradlew :backend:cpu:aljabr-backend-cpu:jmh
```

Run one workload class using JMH's class-name filter:

```bash
./gradlew :backend:cpu:aljabr-backend-cpu:jmh -PjmhArgs='-f 2 -wi 5 -i 8 -w 1s -r 1s CpuFlashAttentionRankTwoBenchmark'
```

The Gradle task supplies the standard fork/warmup/measurement defaults. The
`jmhArgs` project property replaces those defaults, so include every desired
JMH option when setting it. To retain raw results for analysis, add for example:

```text
-rf json -rff build/reports/jmh/cpu-attention.json
```

For allocation analysis, use JMH's GC profiler (for example, `-prof gc`) and
record the exact JDK, JVM flags, OS, CPU model, available processors, and commit
SHA with each result.

## Interpreting results

- Do not compare raw operations/second across the three classes as if they
  represented the same work. Rank-4 includes batch-head and optional mask
  dimensions; rank-2 is a full sequence-to-sequence tensor operation; KV-cache
  streaming computes one query against a committed prefix.
- Compare parameter-matched points within a class first. Cross-class analysis
  should be framed as an end-to-end workload comparison and should explicitly
  state the differing query count, batch/head layout, masking, cache format,
  and output contract.
- Heap and block-compressed KV-cache results measure different storage-provider
  paths. They are not a codec-only comparison. The reference TurboQuant codec
  is intended for correctness/format validation, not production throughput.
- The benchmark classes currently do not share a common numerical reference
  harness. Do not infer equivalent numerical accuracy solely from performance
  results. Pair performance measurements with correctness and non-finite-input
  conformance tests.
- Microbenchmarks of dot products, exponentials, softmax, and accumulation
  helpers answer narrower questions. They should not replace these
  end-to-end measurements when evaluating production-path changes.

## Reproducibility checklist

1. Use the same JDK distribution/version and JVM flags for compared runs.
2. Run on an otherwise idle machine and note CPU power/performance settings.
3. Keep the commit SHA and complete JMH command beside the JSON output.
4. Use multiple forks and inspect variance; repeat suspicious or noisy runs.
5. Treat benchmark changes as evidence, not as an automatic reason to change
   production algorithms or accumulation precision.
