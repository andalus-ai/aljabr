package tech.kayys.aljabr.diffusion.video;

import java.util.Objects;
import java.util.function.Function;

/**
 * Composes lazy video chunking, caller-defined batch packing, and bounded
 * batch consumption into one synchronous operation.
 *
 * <p>This is a convenience boundary over the smaller reusable components:
 * {@link VideoFrameSequenceChunker}, {@link VideoFrameBatchStream}, and
 * {@link VideoFrameBatchConsumer}. It does not own the source sequence,
 * choose a codec or tensor backend, schedule work, or retain produced batches.</p>
 *
 * <p>The source conditioning owner must remain open for the duration of this
 * call. Each packed batch is owned and closed by the consumer before the
 * next chunk is requested. The processor must not retain a batch after its
 * callback unless it copies or retains the required data independently.</p>
 */
public final class VideoFrameBatchPipeline {
    private VideoFrameBatchPipeline() {
    }

    /**
     * Packs and processes bounded chunks, returning a terminal outcome.
     *
     * <p>Packing is lazy: the packer is invoked only when the consumer requests
     * the next batch. At most one produced batch is held by this pipeline at a
     * time. Runtime failures from chunk iteration or packing are represented
     * in the returned result, as are processing, close, cancellation, and
     * progress-listener failures.</p>
     *
     * @param sequence validated source frame sequence
     * @param chunkSize maximum number of frames passed to the packer
     * @param tailPolicy policy for the final incomplete chunk
     * @param batchPacker converts one non-owning chunk view into an owned batch
     * @param processor processes one batch before it is closed
     * @param context cancellation and progress controls for this invocation
     * @param <B> resource-owning batch type
     * @return terminal processing outcome and successfully completed batch count
     */
    public static <B extends AutoCloseable> VideoBatchProcessingResult run(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            Function<? super VideoFrameSequence, ? extends B> batchPacker,
            VideoFrameBatchConsumer.BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context) {
        Objects.requireNonNull(sequence, "sequence");
        Objects.requireNonNull(tailPolicy, "tailPolicy");
        Objects.requireNonNull(batchPacker, "batchPacker");
        Objects.requireNonNull(processor, "processor");
        Objects.requireNonNull(context, "context");

        Iterable<B> batches = VideoFrameBatchStream.mapChunks(
                sequence, chunkSize, tailPolicy, batchPacker);
        return VideoFrameBatchConsumer.consumeWithResult(batches, processor, context);
    }

    /** Runs with no cancellation or progress listener. */
    public static <B extends AutoCloseable> VideoBatchProcessingResult run(
            VideoFrameSequence sequence,
            int chunkSize,
            VideoFrameSequenceChunker.TailPolicy tailPolicy,
            Function<? super VideoFrameSequence, ? extends B> batchPacker,
            VideoFrameBatchConsumer.BatchProcessor<? super B> processor) {
        return run(sequence, chunkSize, tailPolicy, batchPacker, processor,
                VideoBatchProcessingContext.defaults());
    }
}
