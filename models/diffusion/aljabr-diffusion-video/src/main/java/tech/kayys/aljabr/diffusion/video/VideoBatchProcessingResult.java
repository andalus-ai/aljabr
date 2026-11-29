package tech.kayys.aljabr.diffusion.video;

import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CancellationException;

/**
 * Terminal outcome of one synchronous video batch-consumption run.
 *
 * @param outcome terminal state
 * @param completedBatches batches processed successfully, including any cleanup required by the consumer
 * @param failure cancellation or processing failure, when present
 */
public record VideoBatchProcessingResult(
        Outcome outcome,
        long completedBatches,
        Optional<Exception> failure) {

    public VideoBatchProcessingResult {
        outcome = Objects.requireNonNull(outcome, "outcome");
        failure = Objects.requireNonNull(failure, "failure");
        if (completedBatches < 0) {
            throw new IllegalArgumentException("completedBatches must not be negative");
        }
        switch (outcome) {
            case COMPLETED -> {
                if (failure.isPresent()) {
                    throw new IllegalArgumentException("completed result must not contain a failure");
                }
            }
            case CANCELLED -> {
                if (failure.isEmpty() || !(failure.get() instanceof CancellationException)) {
                    throw new IllegalArgumentException("cancelled result requires a CancellationException");
                }
            }
            case FAILED -> {
                if (failure.isEmpty() || failure.get() instanceof CancellationException) {
                    throw new IllegalArgumentException("failed result requires a non-cancellation exception");
                }
            }
        }
    }

    public boolean completedNormally() {
        return outcome == Outcome.COMPLETED;
    }

    public boolean wasCancelled() {
        return outcome == Outcome.CANCELLED;
    }

    public boolean failed() {
        return outcome == Outcome.FAILED;
    }

    public enum Outcome {
        COMPLETED,
        CANCELLED,
        FAILED
    }
}
