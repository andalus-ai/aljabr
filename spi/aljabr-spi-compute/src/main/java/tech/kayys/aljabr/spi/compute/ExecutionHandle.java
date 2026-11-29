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
 * Completion handle for one submitted operation.
 *
 * <p>Submission retains all declared storage before handing work to an
 * executor. The retained references are released after the task exits and
 * before completion is published. Dependency-aware submissions retain their
 * resources while waiting for prerequisites as well as while executing.</p>
 *
 * <p>The handle exposes a read-only completion stage; callers cannot mutate
 * its future. Cancellation requests are cooperative and never interrupt the
 * executor thread or release resources while a task is running.</p>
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
     * Retains the operation's storage and submits its task immediately.
     *
     * @throws RuntimeException or Error if resource acquisition or submission fails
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
     * observe cancellation. A cancellation request never interrupts the
     * executor thread and never releases resources while the task is running.
     */
    public static <T> ExecutionHandle<T> submitCancellable(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            CancellableTask<T> task) {
        return submitInternal(executor, resources,
                Objects.requireNonNull(task, "task"));
    }

    /**
     * Retains operation storage immediately, waits for all prerequisite handles
     * to succeed, and then submits the task to the supplied executor.
     *
     * <p>If a prerequisite fails or is cancelled, the task is not submitted and
     * the retained storage is released before this handle completes.</p>
     */
    public static <T> ExecutionHandle<T> submitAfter(
            Executor executor,
            Collection<? extends TensorStorage> resources,
            Collection<? extends ExecutionHandle<?>> dependencies,
            CheckedSupplier<T> task) {
        Objects.requireNonNull(executor, "executor");
        Objects.requireNonNull(dependencies, "dependencies");
        Objects.requireNonNull(task, "task");
        List<CompletableFuture<?>> prerequisites = dependencies.stream()
                .map(dependency -> Objects.requireNonNull(dependency, "dependency").completion)
                .map(completion -> (CompletableFuture<?>) completion)
                .toList();
        OperationResourceLease lease = OperationResourceLease.acquire(resources);
        ExecutionHandle<T> handle = new ExecutionHandle<>();
        CompletableFuture.allOf(prerequisites.toArray(CompletableFuture<?>[]::new))
                .whenComplete((ignored, dependencyFailure) -> {
                    if (dependencyFailure != null) {
                        handle.failBeforeExecution(lease, unwrapCompletionFailure(dependencyFailure));
                        return;
                    }
                    try {
                        executor.execute(() -> handle.run(ignoredToken -> task.get(), lease));
                    } catch (RuntimeException | Error submissionFailure) {
                        handle.releaseAfterFailure(lease, submissionFailure);
                        handle.publish(null, submissionFailure);
                    }
                });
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
     * @return true when the request was accepted; false if the operation is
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

        try {
            lease.close();
        } catch (Throwable cleanupFailure) {
            if (failure == null) {
                failure = cleanupFailure;
            } else if (cleanupFailure != failure) {
                failure.addSuppressed(cleanupFailure);
            }
        }

        synchronized (lifecycleLock) {
            if (failure != null) {
                state.set(ExecutionState.FAILED);
                completion.completeExceptionally(failure);
            } else if (cancellationToken.isCancellationRequested()) {
                state.set(ExecutionState.CANCELLED);
                completion.cancel(false);
            } else {
                state.set(ExecutionState.SUCCEEDED);
                completion.complete(result);
            }
        }
    }

    private void failBeforeExecution(OperationResourceLease lease, Throwable failure) {
        releaseAfterFailure(lease, failure);
        publish(null, failure);
    }

    private void releaseAfterFailure(OperationResourceLease lease, Throwable failure) {
        try {
            lease.close();
        } catch (Throwable cleanupFailure) {
            if (cleanupFailure != failure) {
                failure.addSuppressed(cleanupFailure);
            }
        }
    }

    private void publish(T result, Throwable failure) {
        synchronized (lifecycleLock) {
            if (failure == null) {
                state.set(ExecutionState.SUCCEEDED);
                completion.complete(result);
            } else {
                state.set(ExecutionState.FAILED);
                completion.completeExceptionally(failure);
            }
        }
    }

    private static Throwable unwrapCompletionFailure(Throwable failure) {
        Throwable current = failure;
        while (current instanceof CompletionException && current.getCause() != null) {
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
