package tech.kayys.aljabr.diffusion.video;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Packs a validated frame sequence into contiguous backend-neutral heap memory. */
public final class VideoFrameBatchPacker {
    private VideoFrameBatchPacker() {
    }

    /**
     * Creates a lazy stream of independently owned packed batches from bounded
     * frame chunks. Packing occurs only when an iterator's next() is requested.
     *
     * <p>Each batch owns its packed heap buffer and does not depend on the source
     * conditioning-set lifetime after packing. The source owner must remain open
     * while the stream may still request and pack further chunks.</p>
     *
     * @param sequence source frames in validated temporal order
     * @param chunkSize maximum frames per packed batch
     * @param tailPolicy policy for a final incomplete chunk
     * @param layout contiguous output layout for every batch
     * @return repeatable, pull-based stream of packed batches
     */
    public static Iterable<VideoFrameBatch> stream(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            VideoFrameBatchLayout layout) {
        Objects.requireNonNull(layout, "layout");
        return VideoFrameBatchStream.mapChunks(
                sequence, chunkSize, tailPolicy, chunk -> pack(chunk, layout));
    }


    /**
     * Packs and consumes bounded frame chunks one at a time.
     *
     * <p>This convenience method composes {@link #stream(VideoFrameSequence, int,
     * VideoFrameSequenceChunker.TailPolicy, VideoFrameBatchLayout)} with
     * {@link VideoFrameBatchValueConsumer}. Each packed batch is an ordinary
     * heap-owned value; it is not closed by the consumer. The source
     * conditioning owner must remain open until this method returns because
     * subsequent chunks are packed lazily.</p>
     *
     * @param sequence source frames in validated temporal order
     * @param chunkSize maximum frames per packed batch
     * @param tailPolicy policy for a final incomplete chunk
     * @param layout contiguous output layout for every batch
     * @param processor operation applied to each packed batch
     * @return number of successfully processed packed batches
     * @throws Exception if packing, iteration, processing, cancellation polling,
     *                   or progress notification fails
     */
    public static long consume(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            VideoFrameBatchLayout layout,
            VideoFrameBatchValueConsumer.BatchProcessor<? super VideoFrameBatch> processor)
            throws Exception {
        return consume(sequence, chunkSize, tailPolicy, layout, processor,
                VideoBatchProcessingContext.defaults());
    }

    /**
     * Packs and consumes bounded frame chunks with cancellation and progress.
     *
     * <p>Processing is synchronous and pull-based. The next chunk is not packed
     * until the previous batch has been processed and its progress callback
     * has completed. No executor, scheduler, or prefetch queue is introduced.</p>
     */
    public static long consume(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            VideoFrameBatchLayout layout,
            VideoFrameBatchValueConsumer.BatchProcessor<? super VideoFrameBatch> processor,
            VideoBatchProcessingContext context) throws Exception {
        return VideoFrameBatchValueConsumer.consume(
                stream(sequence, chunkSize, tailPolicy, layout), processor, context);
    }

    /** Packs and consumes bounded chunks, returning a structured terminal outcome. */
    public static VideoBatchProcessingResult consumeWithResult(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            VideoFrameBatchLayout layout,
            VideoFrameBatchValueConsumer.BatchProcessor<? super VideoFrameBatch> processor) {
        return consumeWithResult(sequence, chunkSize, tailPolicy, layout, processor,
                VideoBatchProcessingContext.defaults());
    }

    /**
     * Packs and consumes bounded chunks with cancellation, progress, and a
     * structured terminal outcome. Ordinary exceptions are captured by the
     * value consumer; invalid arguments are rejected eagerly.
     */
    public static VideoBatchProcessingResult consumeWithResult(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            VideoFrameBatchLayout layout,
            VideoFrameBatchValueConsumer.BatchProcessor<? super VideoFrameBatch> processor,
            VideoBatchProcessingContext context) {
        Objects.requireNonNull(processor, "processor");
        Objects.requireNonNull(context, "context");
        Iterable<VideoFrameBatch> batches = stream(sequence, chunkSize, tailPolicy, layout);
        return VideoFrameBatchValueConsumer.consumeWithResult(batches, processor, context);
    }

    /**
     * Packs all frames into the requested layout, converting per-frame HWC/CHW
     * storage as necessary. All frames must have identical width, height, and
     * channel count.
     *
     * <p>The returned batch owns a new copy and is independent of the source
     * sequence and its conditioning-set lifecycle.</p>
     */
    public static VideoFrameBatch pack(VideoFrameSequence sequence, VideoFrameBatchLayout layout) {
        Objects.requireNonNull(sequence, "sequence");
        Objects.requireNonNull(layout, "layout");

        VideoFrameConditioningData first = sequence.firstFrame();
        int width = first.width();
        int height = first.height();
        int channels = first.channels();
        long valueCount;
        try {
            long valuesPerFrame = Math.multiplyExact(Math.multiplyExact((long) height, width), channels);
            valueCount = Math.multiplyExact((long) sequence.frameCount(), valuesPerFrame);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("packed video batch dimensions overflow", overflow);
        }
        if (valueCount > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("packed video batch exceeds Java array capacity");
        }

        float[] packed = new float[(int) valueCount];
        List<VideoFrameBatchMetadata> metadata = new ArrayList<>(sequence.frameCount());
        for (int t = 0; t < sequence.frameCount(); t++) {
            VideoFrameConditioningData frame = sequence.frames().get(t);
            if (frame.width() != width || frame.height() != height || frame.channels() != channels) {
                throw new IllegalArgumentException(
                        "all frames must have identical width, height, and channel count; frame "
                                + frame.sequenceIndex() + " differs");
            }
            float[] source = frame.pixels();
            boolean sourceHwc = frame.layout() == DecodedVideoFrame.Layout.HWC;
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    for (int c = 0; c < channels; c++) {
                        int sourceIndex = sourceHwc
                                ? ((y * width + x) * channels + c)
                                : ((c * height + y) * width + x);
                        int targetIndex = layout == VideoFrameBatchLayout.THWC
                                ? (((t * height + y) * width + x) * channels + c)
                                : (((t * channels + c) * height + y) * width + x);
                        packed[targetIndex] = source[sourceIndex];
                    }
                }
            }
            metadata.add(VideoFrameBatchMetadata.from(frame));
        }
        return new VideoFrameBatch(sequence.frameCount(), height, width, channels,
                layout, packed, metadata);
    }
}
