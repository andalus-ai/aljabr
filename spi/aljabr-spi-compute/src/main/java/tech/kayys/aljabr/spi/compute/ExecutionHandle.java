package tech.kayys.aljabr.spi.compute;

import java.util.Collection;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicReference;

import tech.kayys.aljabr.core.memory.TensorStorage;

/**
 * Completion handle for one submitted operation.
 *
 * <p>Submission retains all declared storage before handing work to the
 * executor. The retained references are released after the task exits and
 * before completion is published. The handle exposes a read-only completion
 * stage; callers cannot cancel the underlying operation by mutating its
 * future.</p>
 *
 * <p>Cancellation and cross-queue dependencies are intentionally not part of
 * this first primitive. Providers must not infer cancellation or ordering
 * guarantees from this type.</p>
 */
public final class ExecutionHandle<T> {

    private final CompletableFuture<T> completion = new CompletableFuture<>();
    private final AtomicReference<ExecutionState> state =
            new AtomicReference<>(ExecutionState.SUBMITTED);

    private ExecutionHandle() {
    }

    /**
     * Retains the operation's storage and submits its task.
     *
     * @throws RuntimeException or Error if resource acquisition or submission fails
     */
    public static <T> ExecutionHandle<T> submit(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            CheckedSupplier<T> task) {
        Objects.requireNonNull(executor, "executor");
        Objects.requireNonNull(task, "task");

        OperationResourceLease lease = OperationResourceLease.acquire(resources);
        ExecutionHandle<T> handle = new ExecutionHandle<>();
        try {
            executor.execute(() -> handle.run(task, lease));
        } catch (RuntimeException | Error submissionFailure) {
            try {
                lease.close();
            } catch (RuntimeException | Error cleanupFailure) {
                submissionFailure.addSuppressed(cleanupFailure);
            }
            handle.state.set(ExecutionState.FAILED);
            throw submissionFailure;
        }
        return handle;
    }

    /** Read-only completion stage. Completion is published after resource cleanup. */
    public CompletionStage<T> completion() {
        return completion.minimalCompletionStage();
    }

    /** Current operation state. */
    public ExecutionState state() {
        return state.get();
    }

    /** Whether the operation reached a terminal state. */
    public boolean isDone() {
        return state.get().isTerminal();
    }

    /** Waits for completion and returns the result, propagating task failures. */
    public T await() {
        return completion.join();
    }

    private void run(CheckedSupplier<T> task, OperationResourceLease lease) {
        state.set(ExecutionState.RUNNING);
        T result = null;
        Throwable failure = null;
        try {
            result = task.get();
        } catch (Throwable taskFailure) {
            failure = taskFailure;
        }

        try {
            lease.close();
        } catch (Throwable cleanupFailure) {
            if (failure == null) {
                failure = cleanupFailure;
            } else if (cleanupFailure != failure) {
                failure.addSuppressed(cleanupFailure);
            }
        }

        if (failure == null) {
            state.set(ExecutionState.SUCCEEDED);
            completion.complete(result);
        } else {
            state.set(ExecutionState.FAILED);
            completion.completeExceptionally(failure);
        }
    }

    @FunctionalInterface
    public interface CheckedSupplier<T> {
        T get() throws Exception;
    }
}
