package tech.kayys.aljabr.spi.compute;

import java.util.Collection;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicReference;

import tech.kayys.aljabr.core.memory.TensorStorage;

/**
 * Completion handle for one accepted compute operation.
 *
 * <p>Each operation retains its declared storage before it is submitted or
 * begins waiting for dependencies. The lease is released only after the task
 * can no longer access that storage, and before completion is published.</p>
 *
 * <p>Dependencies are completion relationships, not queue identities. They
 * never block a worker while waiting for another operation.</p>
 */
public final class ExecutionHandle<T> {

    private final CompletableFuture<T> completion = new CompletableFuture<>();
    private final AtomicReference<ExecutionState> state =
            new AtomicReference<>(ExecutionState.SUBMITTED);
    private final Object lifecycleLock = new Object();
    private final ExecutionCancellationToken cancellationToken =
            new ExecutionCancellationToken();

    private ExecutionHandle() {
    }

    /**
     * Retains operation storage and submits a task immediately.
     *
     * <p>The task does not receive a cancellation token. A cancellation
     * request can prevent queued work from starting or suppress a running
     * task's result, but cannot interrupt that task.</p>
     */
    public static <T> ExecutionHandle<T> submit(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            CheckedSupplier<T> task) {
        Objects.requireNonNull(task, "task");
        return submitInternal(executor, resources, ignored -> task.get());
    }

    /**
     * Retains operation storage and submits a task that can cooperatively
     * observe cancellation. Cancellation never interrupts the executor thread
     * and never releases storage while the task is running.
     */
    public static <T> ExecutionHandle<T> submitCancellable(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            CancellableTask<T> task) {
        return submitInternal(executor, resources,
                Objects.requireNonNull(task, "task"));
    }

    /**
     * Retains storage immediately and schedules the task only after every
     * dependency has completed successfully.
     *
     * <p>No executor thread is blocked while dependencies are pending. The
     * task is submitted to {@code executor}, which may differ from every
     * dependency's executor. The supplied executor controls the execution
     * thread and may legally execute inline. A prerequisite failure or
     * cancellation skips the task and releases this operation's lease before
     * publishing completion.</p>
     */
    public static <T> ExecutionHandle<T> submitAfter(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            Collection<? extends ExecutionHandle<?>> dependencies,
            CheckedSupplier<T> task) {
        Objects.requireNonNull(executor, "executor");
        Objects.requireNonNull(dependencies, "dependencies");
        Objects.requireNonNull(task, "task");

        List<ExecutionHandle<?>> prerequisites = List.copyOf(dependencies);
        if (prerequisites.isEmpty()) {
            return submit(executor, resources, task);
        }

        OperationResourceLease lease = OperationResourceLease.acquire(resources);
        ExecutionHandle<T> handle = new ExecutionHandle<>();
        try {
            CompletableFuture<?>[] completions = prerequisites.stream()
                    .map(dependency -> dependency.completion)
                    .toArray(CompletableFuture<?>[]::new);

            CompletableFuture.allOf(completions).whenComplete((ignored, failure) -> {
                if (failure != null) {
                    handle.failBeforeExecution(lease, unwrapCompletionFailure(failure));
                    return;
                }
                try {
                    executor.execute(() -> handle.run(ignoredToken -> task.get(), lease));
                } catch (RuntimeException | Error submissionFailure) {
                    handle.failBeforeExecution(lease, submissionFailure);
                }
            });
        } catch (RuntimeException | Error registrationFailure) {
            handle.releaseAfterFailure(lease, registrationFailure);
            throw registrationFailure;
        }
        return handle;
    }

    private static <T> ExecutionHandle<T> submitInternal(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            CancellableTask<T> task) {
        Objects.requireNonNull(executor, "executor");
        OperationResourceLease lease = OperationResourceLease.acquire(resources);
        ExecutionHandle<T> handle = new ExecutionHandle<>();
        try {
            executor.execute(() -> handle.run(task, lease));
        } catch (RuntimeException | Error submissionFailure) {
            handle.releaseAfterFailure(lease, submissionFailure);
            throw submissionFailure;
        }
        return handle;
    }

    /**
     * Requests cooperative cancellation.
     *
     * @return true if the request was accepted; false if the operation is
     * already terminal. A true result does not mean execution has stopped.
     */
    public boolean cancel() {
        synchronized (lifecycleLock) {
            if (state.get().isTerminal()) {
                return false;
            }
            cancellationToken.requestCancellation();
            return true;
        }
    }

    /** Whether cancellation has been requested, independently of completion. */
    public boolean isCancellationRequested() {
        return cancellationToken.isCancellationRequested();
    }

    /** Read-only completion stage; completion is published after lease cleanup. */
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

    /** Waits for completion and propagates task or cancellation failures. */
    public T await() {
        return completion.join();
    }

    private void run(CancellableTask<T> task, OperationResourceLease lease) {
        boolean skipTask;
        synchronized (lifecycleLock) {
            skipTask = cancellationToken.isCancellationRequested();
            if (!skipTask) {
                state.set(ExecutionState.RUNNING);
            }
        }

        T result = null;
        Throwable failure = null;
        if (!skipTask) {
            try {
                result = task.get(cancellationToken);
            } catch (CancellationException cancellation) {
                if (!cancellationToken.isCancellationRequested()) {
                    failure = cancellation;
                }
            } catch (Throwable taskFailure) {
                failure = taskFailure;
            }
        }

        Throwable cleanupFailure = closeLease(lease);
        if (cleanupFailure != null) {
            if (failure == null) {
                failure = cleanupFailure;
            } else if (cleanupFailure != failure) {
                failure.addSuppressed(cleanupFailure);
            }
        }
        finish(result, failure, false);
    }

    private void failBeforeExecution(OperationResourceLease lease, Throwable failure) {
        boolean cancellationFailure = failure instanceof CancellationException;
        Throwable cleanupFailure = closeLease(lease);
        if (cleanupFailure != null && cleanupFailure != failure) {
            if (cancellationFailure) {
                cleanupFailure.addSuppressed(failure);
                failure = cleanupFailure;
                cancellationFailure = false;
            } else {
                failure.addSuppressed(cleanupFailure);
            }
        }
        finish(null, failure, cancellationFailure);
    }

    private void releaseAfterFailure(OperationResourceLease lease, Throwable failure) {
        Throwable cleanupFailure = closeLease(lease);
        if (cleanupFailure != null && cleanupFailure != failure) {
            failure.addSuppressed(cleanupFailure);
        }
    }

    private Throwable closeLease(OperationResourceLease lease) {
        try {
            lease.close();
            return null;
        } catch (Throwable cleanupFailure) {
            return cleanupFailure;
        }
    }

    private void finish(T result, Throwable failure, boolean cancellationFailure) {
        ExecutionState terminal;
        synchronized (lifecycleLock) {
            if (failure != null) {
                terminal = cancellationFailure
                        ? ExecutionState.CANCELLED : ExecutionState.FAILED;
            } else if (cancellationToken.isCancellationRequested()) {
                terminal = ExecutionState.CANCELLED;
            } else {
                terminal = ExecutionState.SUCCEEDED;
            }
            state.set(terminal);
        }

        if (terminal == ExecutionState.CANCELLED) {
            completion.cancel(false);
        } else if (terminal == ExecutionState.FAILED) {
            completion.completeExceptionally(failure);
        } else {
            completion.complete(result);
        }
    }

    private static Throwable unwrapCompletionFailure(Throwable failure) {
        Throwable current = failure;
        while ((current instanceof CompletionException
                || current instanceof java.util.concurrent.ExecutionException)
                && current.getCause() != null) {
            current = current.getCause();
        }
        return current;
    }

    @FunctionalInterface
    public interface CheckedSupplier<T> {
        T get() throws Exception;
    }

    @FunctionalInterface
    public interface CancellableTask<T> {
        T get(ExecutionCancellationToken cancellationToken) throws Exception;
    }
}
