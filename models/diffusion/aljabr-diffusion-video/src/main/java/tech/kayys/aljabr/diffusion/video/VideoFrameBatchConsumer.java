package tech.kayys.aljabr.diffusion.video;

import java.util.Iterator;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongConsumer;

/**
 * Consumes resource-owning video batches one at a time.
 *
 * <p>Each batch is processed inside a try-with-resources scope and closed
 * before the iterator is asked for the next batch. The consumer therefore
 * holds at most one batch returned by the source at a time. It does not
 * retain completed batches or own the source sequence.</p>
 */
public final class VideoFrameBatchConsumer {
    private VideoFrameBatchConsumer() {
    }

    /**
     * Processes and closes each batch before requesting the next one.
     *
     * <p>Uses default controls: no cancellation and no progress listener.</p>
     */
    public static <B extends AutoCloseable> long consume(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor) throws Exception {
        return consume(batches, processor, VideoBatchProcessingContext.defaults());
    }

    /**
     * Processes resource-owning batches with synchronous cancellation and
     * progress reporting.
     *
     * <p>Cancellation is checked before requesting each next batch, before
     * processing it, and after the processor returns. A callback already in
     * progress is not interrupted. If cancellation is observed while a batch
     * is open, that batch is still closed and is not counted as completed.
     * Progress is reported only after successful processing and close. A
     * progress-listener failure stops consumption after the batch is closed.</p>
     *
     * <p>If processing fails, the current batch is still closed and any
     * close failure is attached to the processing failure as a suppressed
     * exception. If closing fails after successful processing, iteration
     * stops and the close failure is propagated.</p>
     *
     * @param batches lazy source of resource-owning batches
     * @param processor operation to perform for each batch
     * @param context cancellation and progress controls for this run
     * @param <B> batch type
     * @return number of batches successfully processed and closed
     * @throws Exception if processing or closing a batch fails
     */
    public static <B extends AutoCloseable> long consume(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context) throws Exception {
        return consumeInternal(batches, processor, context, ignored -> { });
    }

    private static <B extends AutoCloseable> long consumeInternal(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context,
            LongConsumer completedBatchObserver) throws Exception {
        Objects.requireNonNull(batches, "batches");
        Objects.requireNonNull(processor, "processor");
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(completedBatchObserver, "completedBatchObserver");

        long processed = 0;
        Iterator<? extends B> iterator = batches.iterator();
        while (true) {
            context.throwIfCancellationRequested();
            if (!iterator.hasNext()) {
                return processed;
            }
            context.throwIfCancellationRequested();

            B batch = Objects.requireNonNull(iterator.next(), "batch");
            try (B ownedBatch = batch) {
                context.throwIfCancellationRequested();
                processor.process(ownedBatch);
                context.throwIfCancellationRequested();
            }
            processed = Math.incrementExact(processed);
            completedBatchObserver.accept(processed);
            context.reportProgress(processed);
        }
    }


    /**
     * Consumes batches and returns a terminal summary instead of propagating
     * ordinary processing failures or cancellation.
     *
     * <p>Argument validation failures are still thrown. Exceptions raised
     * during iteration, processing, resource cleanup, cancellation polling,
     * or progress notification are captured in the result. Fatal errors are
     * not caught. A cancellation exception is classified as CANCELLED;
     * other exceptions are classified as FAILED.</p>
     *
     * @param batches lazy source of resource-owning batches
     * @param processor operation to perform for each batch
     * @param context cancellation and progress controls for this run
     * @param <B> batch type
     * @return terminal outcome and count of batches successfully processed and closed
     */
    /** Uses default controls and returns a structured terminal outcome. */
    public static <B extends AutoCloseable> VideoBatchProcessingResult consumeWithResult(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor) {
        return consumeWithResult(batches, processor, VideoBatchProcessingContext.defaults());
    }

    public static <B extends AutoCloseable> VideoBatchProcessingResult consumeWithResult(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context) {
        Objects.requireNonNull(batches, "batches");
        Objects.requireNonNull(processor, "processor");
        Objects.requireNonNull(context, "context");

        AtomicLong completed = new AtomicLong();
        try {
            long total = consumeInternal(batches, processor, context, completed::set);
            return new VideoBatchProcessingResult(
                    VideoBatchProcessingResult.Outcome.COMPLETED,
                    total,
                    Optional.empty());
        } catch (CancellationException cancelled) {
            return new VideoBatchProcessingResult(
                    VideoBatchProcessingResult.Outcome.CANCELLED,
                    completed.get(),
                    Optional.of(cancelled));
        } catch (Exception failure) {
            return new VideoBatchProcessingResult(
                    VideoBatchProcessingResult.Outcome.FAILED,
                    completed.get(),
                    Optional.of(failure));
        }
    }

    /** A batch operation that may fail with a checked exception. */
    @FunctionalInterface
    public interface BatchProcessor<B> {
        void process(B batch) throws Exception;
    }
}
