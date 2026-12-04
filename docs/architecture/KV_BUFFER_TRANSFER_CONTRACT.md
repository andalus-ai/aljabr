# KV buffer transfer contract

Direct borrowing and transfer are separate operations.

A consumer first validates direct compatibility with
`KVCacheBufferCompatibilityValidator`. If the provider's regions cannot be
consumed directly, an application or runtime may explicitly select an optional
`KVCacheBufferTransferService`. Compatibility validation never triggers a
copy and does not select a transfer implementation.

## Contract

- A transfer request names the destination backend, memory domain, exact device
  (for device memory), and element encoding.
- One request transfers both K and V for a layer.
- The transfer preserves the source K/V logical layouts and element encoding.
  Repacking, quantization, and casting are separate transformations and are
  not implicit transfer behavior.
- The returned `CompletionStage` completes only when destination writes are
  visible to a consumer. Consumers must not use the destination before it
  completes successfully.
- The caller keeps the source `KVCacheBufferReadView` open until that stage
  completes. The service must not retain the source view afterward.
- The resulting `KVCacheBufferTransfer` owns the destination allocation.
  Its destination view is valid until the transfer is closed; closing releases
  the destination resource and is idempotent.
- A failed transfer releases any partially allocated destination resources.
- Metadata reports the physical movement class and exact bytes copied across
  K and V. This makes transfer costs observable rather than disguising a copy
  as direct borrowing.

## Lifecycle

1. Validate the source view and layer.
2. Select a transfer service whose `supports` method accepts the target.
3. Keep the source view open and call `transfer`.
4. Await successful stage completion before consuming the destination view.
5. Close the transfer when the consumer has finished; this releases the
   destination allocation.

Transfer is optional and provider/backend-specific. This API does not add a
default CPU-to-device copy path, choose a backend, or claim cross-backend
zero-copy. Existing compatible direct consumers remain on the direct path.


## Multi-layer coordination

`KVCacheBufferTransferCoordinator` composes the one-layer SPI for callers
that need several layers or the complete cache. It preflights every requested
layer with `supports` before starting the first allocation, rejects duplicate
or out-of-range layer indices, and preserves the caller's requested order.
`transferAll` selects every layer in ascending order.

The initial coordinator is sequential by design. It does not assume that a
provider supports concurrent reads from one borrowed source allocation and
does not introduce hidden parallelism. A successful
`KVCacheBufferTransferBatch` owns all per-layer transfers and closes them
in reverse acquisition order. Its byte count is the checked sum of the
per-layer transfer metadata.

Cancellation is cooperative. An in-flight provider stage is allowed to settle;
if it yields a transfer after cancellation was requested, that transfer is
closed rather than published. Previously completed transfers are also closed
on cancellation or failure. The operation's completion stage settles only
after cleanup and after the coordinator has stopped using the source view.
Consequently, callers must keep the source view open until that completion
stage settles, even when they have called `cancel()`. The coordinator
does not claim that provider-native work can be interrupted.


## Route capabilities and cost planning

A transfer service may expose an optional `KVCacheBufferTransferCapabilities`
profile for a specific source/layer/target route. Profiles describe source and
destination backend and memory domains, destination device identity, element
encoding, minimum/preferred byte alignment, maximum concurrent transfers, and
advisory setup/throughput estimates. Providers that cannot publish reliable
metadata return an empty profile; they remain usable through explicit service
selection.

`KVCacheBufferTransferPlanner` considers only services with a matching profile
that also affirm `supports`. The `supports` method remains authoritative and
must remain allocation-free. The planner chooses the lowest estimated duration
for the layer's combined K+V byte length. Estimates are advisory, not latency
guarantees. A zero throughput estimate means unknown cost and contributes only
the setup estimate; overflow saturates at the maximum representable duration.

The concurrency limit is descriptive metadata for future schedulers. The
current multi-layer coordinator remains sequential and does not infer that it
may safely increase concurrency merely because a provider advertises a limit.
No route is selected implicitly by compatibility validation.

The current Metal adapter publishes a concrete profile for CPU
`HOST_NATIVE` FLOAT32 regions to the exact active Metal device's
`DEVICE` memory. It requires element-width alignment and reports a
conservative single-transfer concurrency hint. Setup latency and throughput
remain unknown (zero estimate) until measured on actual hardware; the planner
must not interpret these values as benchmark results. The adapter returns no
profile when its runtime, allocation support, source layout, or destination
route is unsupported.

## Metal transfer calibration

The Metal backend provides an opt-in hardware benchmark. Run it on the Apple
host whose device will execute the transfer:

```bash
ALJABR_METAL_BENCH=1 ./gradlew :backend:metal:aljabr-backend-metal:test \
  --tests '*MetalNativeKVCacheBufferTransferBenchmarkTest'
```

The benchmark warms up each size, measures repeated end-to-end transfer
completion for several K+V payload sizes, and reports median and p95 latency
plus effective MiB/s. It fits a simple setup-intercept/throughput model to the
median measurements and prints a
`MetalKVCacheTransferCostProfile` constructor. The setup value is a fitted
intercept, not an independently isolated allocation measurement; rerun the
benchmark and compare results before treating it as stable. Tune iteration
counts with `ALJABR_METAL_BENCH_WARMUP` and
`ALJABR_METAL_BENCH_ITERATIONS` (defaults: 3 and 9).

Pass the generated profile explicitly when constructing the transfer adapter:

```java
var costs = new MetalKVCacheTransferCostProfile(
    deviceId, measuredSetupNanos, measuredBytesPerSecond, sampleCount);
var transferService = new MetalNativeKVCacheBufferTransferService(binding, costs);
```

A profile applies only to the exact device identity it records. A mismatched
profile contributes unknown costs; it does not affect route compatibility.
The default adapter remains uncalibrated. Calibration is deliberately not
persisted globally or guessed from theoretical bandwidth, because device,
OS, power, and runtime changes can invalidate measurements. Normal test runs
skip the benchmark unless `ALJABR_METAL_BENCH=1` is set.
