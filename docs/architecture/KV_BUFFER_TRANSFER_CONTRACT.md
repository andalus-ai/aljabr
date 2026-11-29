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
