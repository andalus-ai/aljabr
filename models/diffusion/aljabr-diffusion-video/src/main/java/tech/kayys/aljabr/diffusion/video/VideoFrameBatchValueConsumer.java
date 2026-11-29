package tech.kayys.aljabr.diffusion.video;

import java.util.Iterator;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Consumes ordinary value batches one at a time without imposing a resource
 * lifecycle on the batch type.
 *
 * <p>The consumer requests the next value only after the previous processor
 * callback and progress notification have completed. It does not retain
 * completed values, close values, or own the source sequence.</p>
 */
public final class VideoFrameBatchValueConsumer {
    private VideoFrameBatchValueConsumer() {
    }

    /** Processes values with no cancellation or progress callback. */
    public static <B> long consume(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor) throws Exception {
        return consume(batches, processor, VideoBatchProcessingContext.defaults());
    }

    /**
     * Processes one value at a time with synchronous cancellation and progress.
     *
     * <p>Cancellation is checked before asking the iterator for another value,
     * after {@code hasNext()}, and immediately before and after processing.
     * An active processor callback is not interrupted. Progress is reported
     * only after the processor returns successfully and the post-processing
     * cancellation check passes.</p>
     *
     * @param batches lazy source of values
     * @param processor operation to perform for each value
     * @param context cancellation and progress controls for this run
     * @param <B> value batch type; it need not implement {@link AutoCloseable}
     * @return number of successfully processed values
     * @throws Exception if iteration, processing, cancellation polling, or
     *                   progress notification fails
     */
    public static <B> long consume(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context) throws Exception {
        return consumeInternal(batches, processor, context, ignored -> { });
    }

    private static <B> long consumeInternal(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor,
            VideoBatchProcessingContext context,
            java.util.function.LongConsumer completedObserver) throws Exception {
        Objects.requireNonNull(batches, "batches");
        Objects.requireNonNull(processor, "processor");
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(completedObserver, "completedObserver");

        long completed = 0;
        Iterator<? extends B> iterator = batches.iterator();
        while (true) {
            context.throwIfCancellationRequested();
            if (!iterator.hasNext()) {
                return completed;
            }
            context.throwIfCancellationRequested();

            B batch = Objects.requireNonNull(iterator.next(), "batch");
            context.throwIfCancellationRequested();
            processor.process(batch);
            context.throwIfCancellationRequested();

            completed = Math.incrementExact(completed);
            completedObserver.accept(completed);
            context.reportProgress(completed);
        }
    }

    /** Uses default controls and returns a structured terminal outcome. */
    public static <B> VideoBatchProcessingResult consumeWithResult(
            Iterable<? extends B> batches,
            BatchProcessor<? super B> processor) {
        return consumeWithResult(batches, processor, VideoBatchProcessingContext.defaults());
    }

    /**
     * Consumes values and captures ordinary exceptions in a terminal result.
     * Argument validation errors are thrown before processing; fatal JVM
     * errors are not converted into result values.
     */
    public static <B> VideoBatchProcessingResult consumeWithResult(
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

    /** A value-batch operation that may fail with a checked exception. */
    @FunctionalInterface
    public interface BatchProcessor<B> {
        void process(B batch) throws Exception;
    }
}
