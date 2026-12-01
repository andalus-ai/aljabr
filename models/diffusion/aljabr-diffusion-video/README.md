# Aljabr Diffusion Video Conditioning

Optional reusable per-frame conditioning integration for the generic diffusion conditioning SPI.

## Frame preparation

- One VIDEO_FRAME input produces one VideoFrameConditioningData result.
- Each input carries a non-negative sequenceIndex and required timestamp metadata parsed as an ISO-8601 instant.
- Decoding and preprocessing are injected. Codec, source resolution, temporal sampling, resize/crop, normalization, and color-space policy remain application-owned.
- Decoded pixels are immutable heap-owned float arrays with explicit HWC/CHW layout and finite-value validation.

## Lazy sequence chunking

`VideoFrameSequenceChunker` exposes contiguous frame chunks through a repeatable, pull-based `Iterable`.

- Each iterator creates one non-owning sequence view when the consumer requests it; it does not materialize a list of all chunks.
- `INCLUDE_PARTIAL` retains the final non-empty short chunk; `DROP_PARTIAL` emits only complete chunks.
- Each iterator starts independently at the first source frame, and chunks preserve original frame objects, indices, and timestamps.
- Pull-based iteration lets a downstream consumer control how quickly it requests more work. It does not create threads, schedule execution, or provide asynchronous backpressure.
- Chunks do not own or close frame resources; the original prepared conditioning set remains the owner and must stay open while chunks are consumed.

## Sequence view

VideoFrameSequence groups prepared frame results into a validated temporal view.

- Caller order is retained; the sequence does not sort or resample.
- Sequence indices and presentation timestamps must both be strictly increasing.
- Sparse sequence indices are allowed, supporting intentionally sampled frames.
- Duration is elapsed presentation time between the first and last timestamps, not an estimated frame rate.
- The sequence is non-owning. PreparedDiffusionConditioningSet remains the single owner and must stay open while the sequence is in use.
- Mixed prepared conditioning data can be filtered to a video-only view; every VIDEO_FRAME entry must use VideoFrameConditioningData.

## Packed frame batches

VideoFrameBatchPacker materializes a sequence into contiguous, backend-neutral heap memory.

- Output layouts are explicit: THWC or TCHW. Per-frame HWC/CHW source layouts are normalized during packing.
- Frames must have identical width, height, and channel count. Geometry changes are rejected rather than silently resized or padded.
- The batch retains each frame's original input ID, sequence index, and timestamp in matching temporal order.
- The batch owns an independent packed buffer and remains valid after the source prepared conditioning set is closed.
- Public array access is defensive; scalar access is available through logical time/height/width/channel coordinates.
- Packing performs a data copy intentionally. It does not create Aljabr tensors, choose a compute backend, normalize pixel ranges, or assume a model-specific channel convention.
## Temporal sampling

Sampling is an independent policy capability applied after frame preparation.

- `VideoFrameSamplingPolicy` allows applications to provide custom deterministic selection strategies.
- `EvenlySpacedVideoFrameSamplingPolicy` selects a requested count across the sequence, including both endpoints when count is greater than one. A one-frame request selects the lower middle frame. Requests larger than the available sequence are rejected.
- `TimestampIntervalVideoFrameSamplingPolicy` keeps the first frame and then selects the first available frame at or after each fixed interval target measured from the first timestamp. Targets missed by a large gap are skipped rather than causing dense catch-up selection.
- `TimestampWindowVideoFrameSamplingPolicy` selects frames inside an inclusive timestamp window. A window containing no frames yields an empty sampling result.
- `VideoFrameSampler` validates custom policy output: selected frames must be original instances from the source sequence, unique, and in source order.
- Sampling returns a non-owning sequence view. It preserves original sequence indices and timestamps, does not copy pixel data, and does not change ownership.
## Sequence windowing

VideoFrameSequenceWindowing creates immutable, non-owning windows for bounded-memory or chunked processing.

- Window size and start stride are expressed in frame counts; both must be positive.
- A stride smaller than the window size creates overlap; a larger stride intentionally skips frames between windows.
- INCLUDE_PARTIAL retains a final non-empty short window; DROP_PARTIAL emits only complete windows and may return an empty list.
- Windows preserve original frame instances, sequence indices, timestamps, and source ownership. They do not copy pixels, decode, interpolate, or alter temporal metadata.
- Windowing is independent of temporal sampling and can be applied to an already sampled sequence.

No FFmpeg, ImageIO, Python, PyTorch, ComfyUI, tensor backend, or device-selection dependency is introduced.

## Lazy batch mapping

`VideoFrameBatchStream.mapChunks` composes bounded chunking with an injected batch-packing function.

- The mapper is invoked only when the consumer calls `next()`; checking `hasNext()` does not pack or prefetch.
- Each output is handed to the consumer immediately. The stream does not retain previous chunks or produced batch values.
- The consumer owns each returned value. If a packed value owns resources, the consumer must close it after use.
- Iterators are independent and repeatable; each starts from the first frame.
- The source conditioning owner must remain open while chunks are being mapped. A mapper that needs independent lifetime should copy or retain the required data into its returned value.
- The mapper is injected, so this layer does not require a specific packed-batch class, tensor backend, device, codec, or scheduler.

This is synchronous pull-based flow control. It does not create worker threads, prefetch, or provide asynchronous backpressure.

## Bounded-memory batch consumption

`VideoFrameBatchConsumer.consume` processes resource-owning batch values one at a time.

- Each batch is closed with try-with-resources before the source iterator is asked for another value.
- Processing failure still closes the current batch; a close failure is attached as a suppressed exception.
- A close failure after successful processing stops consumption and is propagated; later batches are not requested.
- The method returns the number of batches successfully processed and closed.
- The consumer owns each produced batch, but not the source sequence or its prepared conditioning set.

Compose it with `VideoFrameBatchStream.mapChunks` to pack and consume one bounded chunk at a time. Keep the source conditioning owner open for the duration of the call. The processor must not retain a batch beyond its callback unless it explicitly copies or retains the needed data into independently owned storage.

## Batch processing controls

`VideoBatchProcessingContext` supplies optional synchronous cancellation and progress reporting to `VideoFrameBatchConsumer.consume`.

- Cancellation is polled before requesting the next batch, before processing, and after the processor callback. It does not interrupt an active callback.
- A batch is always closed when cancellation is observed while it is being processed. Cancellation observed before successful completion does not increment the completed count or emit a progress event.
- Progress is emitted after successful processing and close, with the completed batch count and an `OptionalLong` total. Unknown totals remain unknown; the consumer does not pre-count or materialize a lazy source.
- Progress-listener failures stop consumption after the current batch has been closed.
- The context is synchronous and per invocation. It does not introduce executors, scheduling, threads, or asynchronous prefetch.

## Structured processing outcomes

`VideoFrameBatchConsumer.consumeWithResult` provides a terminal summary for callers that prefer an outcome value over exception propagation.

- `COMPLETED` means the source was exhausted normally.
- `CANCELLED` means cancellation was observed. The cancellation exception is retained in the result.
- `FAILED` means iteration, processing, closing, cancellation polling, or progress notification failed for a non-cancellation exception.
- `completedBatches` counts batches that were processed and successfully closed, including when a later progress callback fails.
- Failures are retained as the original exception, including any suppressed close failures. Fatal JVM errors are not converted into result values.
- Argument validation errors are still thrown. The original `consume` methods continue to propagate exceptions for callers that prefer exception-based control flow.

The result does not invent a skipped count: this consumer has no skip policy, and it cannot infer work that a lazy source never yielded.

## Composed batch pipeline

`VideoFrameBatchPipeline.run` is the convenience entry point when an application wants to compose chunking, packing, bounded processing, cleanup, cancellation, progress, and a terminal result in one call.

```java
VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
        sequence,
        8,
        VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
        chunk -> packForYourModel(chunk),
        batch -> runYourModel(batch),
        processingContext);
```

- The packer is injected; the pipeline does not prescribe a pixel layout, tensor type, codec, backend, or device.
- Packing is lazy and happens only as the consumer requests a chunk. The pipeline does not pre-count, prefetch, or retain prior batches.
- Each produced batch is closed before the next chunk is packed. The source conditioning owner remains caller-owned and must stay open for the call.
- Cancellation, progress, and terminal outcomes use the existing `VideoBatchProcessingContext` and `VideoBatchProcessingResult` contracts.
- The lower-level chunker, stream mapper, and consumer remain public and independently usable. This facade is optional convenience, not a replacement or a scheduler.


## Typed packed-batch consumption

`VideoFrameBatchPacker.consume` and `consumeWithResult` compose the packed stream directly with `VideoFrameBatchValueConsumer`.

- Applications provide a typed processor for `VideoFrameBatch` and do not need to manually compose the stream and generic value consumer.
- Chunk packing remains lazy: the next batch is packed only after the prior processor and progress callback complete.
- Tail policy, THWC/TCHW layout, cancellation, progress, and structured outcomes use the same lower-level contracts as the composable APIs.
- Packed batches own independent heap buffers and are not closed by the value consumer.
- The original prepared conditioning owner must remain open until consumption completes because future chunks may still need source frame data.
- The lower-level `stream` and `VideoFrameBatchValueConsumer` APIs remain available when applications need custom composition.

## Bounded value-batch consumption

`VideoFrameBatchValueConsumer` processes ordinary values, including heap-backed `VideoFrameBatch` instances, without requiring `AutoCloseable`.

- The next value is requested only after the previous processor callback and progress notification finish.
- Cancellation, progress, and terminal outcomes reuse `VideoBatchProcessingContext`, `VideoBatchProgress`, and `VideoBatchProcessingResult`.
- The consumer does not close, retain, or claim ownership of values. Their lifecycle remains defined by their actual type and source.
- Use `VideoFrameBatchConsumer` for resource-owning values that must be closed after processing; use this value consumer for ordinary heap-owned batches.
- The source conditioning owner must remain open while lazy packing may still request additional chunks. Already packed `VideoFrameBatch` values own independent buffers.

## Immutable batch transformations

`VideoFrameBatchTransform` and `VideoFrameBatchTransforms` provide reusable, backend-neutral operations on already packed batches.

- `toLayout(THWC|TCHW)` converts contiguous storage layout while preserving logical values and frame provenance. A no-op conversion returns the same immutable batch.
- `affine(scale, offset)` applies an explicit scalar transform to every channel without assuming a pixel range.
- `normalize(mean, standardDeviation)` applies per-channel normalization. The arrays are copied, must match the batch channel count, contain finite values, and use strictly positive standard deviations.
- `compose(...)` applies transformations in declaration order and rejects null transforms or null intermediate results.
- Every value-changing operation returns a new immutable batch with copied metadata. The input is never mutated; non-finite output values are rejected.
- Transforms operate on packed batch values only. Temporal sampling/windowing remains in the sequence APIs, while decoding, resize/crop, color-space conversion, tensor conversion, backend selection, and device placement remain separate responsibilities.
