package tech.kayys.aljabr.backend.cpu;

import java.util.Collection;
import java.util.Objects;
import java.util.concurrent.Executor;

import tech.kayys.aljabr.core.memory.TensorStorage;
import tech.kayys.aljabr.spi.compute.ExecutionHandle;

/**
 * CPU reference adapter for the provider-neutral execution lifecycle.
 *
 * <p>The queue delegates scheduling to an injected executor and delegates
 * resource retention, dependency handling, completion publication, and
 * failure propagation to {@link ExecutionHandle}. It does not own or shut
 * down the supplied executor.</p>
 */
public final class CpuExecutionQueue {

    private final Executor executor;

    public CpuExecutionQueue(Executor executor) {
        this.executor = Objects.requireNonNull(executor, "executor");
    }

    /**
     * Submits CPU work while retaining every storage allocation it may access.
     * The task's storage references are released before its completion is
     * published, whether it succeeds or fails.
     */
    public <T> ExecutionHandle<T> submit(
            Collection<? extends TensorStorage> resources,
            ExecutionHandle.CheckedSupplier<T> task) {
        return ExecutionHandle.submit(executor, resources, task);
    }

    /**
     * Submits cooperative CPU work. Cancellation is observed through the
     * supplied token; the queue never interrupts its executor's worker thread.
     */
    public <T> ExecutionHandle<T> submitCancellable(
            Collection<? extends TensorStorage> resources,
            ExecutionHandle.CancellableTask<T> task) {
        return ExecutionHandle.submitCancellable(executor, resources, task);
    }

    /**
     * Submits CPU work after all dependencies complete successfully.
     * Dependencies may belong to other queues or executors.
     */
    public <T> ExecutionHandle<T> submitAfter(
            Collection<? extends TensorStorage> resources,
            Collection<? extends ExecutionHandle<?>> dependencies,
            ExecutionHandle.CheckedSupplier<T> task) {
        return ExecutionHandle.submitAfter(executor, resources, dependencies, task);
    }
}
