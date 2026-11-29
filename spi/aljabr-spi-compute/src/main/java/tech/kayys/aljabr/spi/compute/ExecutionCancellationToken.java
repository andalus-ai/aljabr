package tech.kayys.aljabr.spi.compute;

import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Thread-safe cooperative cancellation signal for one execution.
 *
 * <p>The token does not interrupt threads or release resources. Tasks should
 * check it at safe points where stopping will leave provider state consistent.</p>
 */
public final class ExecutionCancellationToken {

    private final AtomicBoolean requested = new AtomicBoolean();

    ExecutionCancellationToken() {
    }

    /** Whether the owning execution has received a cancellation request. */
    public boolean isCancellationRequested() {
        return requested.get();
    }

    /**
     * Throws when cancellation has been requested. Use at safe task checkpoints.
     */
    public void throwIfCancellationRequested() {
        if (isCancellationRequested()) {
            throw new CancellationException("Execution cancellation requested");
        }
    }

    void requestCancellation() {
        requested.set(true);
    }
}
