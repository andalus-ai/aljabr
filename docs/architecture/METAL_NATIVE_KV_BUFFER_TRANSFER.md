# CPU native to Metal KV buffer transfer

`MetalNativeKVCacheBufferTransferService` is the first concrete implementation
of the optional KV-buffer transfer SPI.

## Supported route

- Source: CPU FFM-native allocation (`HOST_NATIVE`, backend `cpu`).
- Encoding: FLOAT32.
- Layout: contiguous sequence-major K and V regions.
- Destination: shared-storage Metal buffers on the exact initialized Metal
  device (`DEVICE`, backend `metal`).

Heap-backed CPU buffers, other element encodings, padded/non-contiguous layouts,
and other accelerator devices are not supported by this adapter. The service
returns false from `supports` for unsupported routes.

## Transfer behavior

The adapter waits for the source view's readiness stage, then copies the
committed K and V region for the requested layer into newly allocated Metal
buffers. It does not copy unused cache capacity. The resulting destination
view exposes only the committed prefix and retains the same logical geometry.

The returned transfer owns the destination Metal storage. Close the transfer
after all destination consumers have finished; this closes the destination
view and releases both retained Metal buffers. A failed copy releases the
partially allocated destination storage.

This is an explicit host-to-device copy even on Apple unified-memory systems:
the source FFM allocation and destination MTLBuffer are distinct allocations.
It is not direct borrowing or zero-copy.

## Scope

This initial adapter transfers one layer per request. Callers can issue one
transfer per layer when they need a complete multi-layer cache. It does not
select itself automatically, mutate the source, convert element encodings,
or add a Metal-specific policy to the core cache API.
