package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayDeque;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.TensorStorage;
import tech.kayys.aljabr.spi.compute.ExecutionState;

class CpuExecutionQueueTest {

    @Test
    void retainsStorageUntilTaskFinishesAndPublishesCompletionAfterRelease() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();

        var handle = queue.submit(List.of(storage), () -> {
            assertEquals(1, storage.references());
            return "completed";
        });

        assertEquals(2, storage.references(), "submission must retain before enqueue");
        assertEquals(ExecutionState.SUBMITTED, handle.state());
        assertFalse(handle.isDone());

        storage.release(); // relinquish the caller's ownership
        assertEquals(1, storage.references(), "the in-flight operation must keep storage alive");

        executor.runNext();

        assertEquals(0, storage.references(), "operation lease must be released before completion");
        assertEquals("completed", handle.await());
        assertEquals(ExecutionState.SUCCEEDED, handle.state());
        assertTrue(handle.isDone());
    }

    @Test
    void propagatesTaskFailureAndStillReleasesOperationResources() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        IllegalStateException taskFailure = new IllegalStateException("kernel failed");

        var handle = queue.submit(List.of(storage), () -> {
            throw taskFailure;
        });

        executor.runNext();

        CompletionException observed = assertThrows(CompletionException.class, handle::await);
        assertSame(taskFailure, observed.getCause());
        assertEquals(ExecutionState.FAILED, handle.state());
        assertEquals(1, storage.references(), "only caller ownership should remain");
        storage.release();
        assertEquals(0, storage.references());
    }

    @Test
    void rejectedSubmissionRollsBackRetainedResources() {
        Executor rejectingExecutor = command -> {
            throw new RejectedExecutionException("queue closed");
        };
        CpuExecutionQueue queue = new CpuExecutionQueue(rejectingExecutor);
        CountingStorage storage = new CountingStorage();

        assertThrows(RejectedExecutionException.class,
                () -> queue.submit(List.of(storage), () -> "never executed"));

        assertEquals(1, storage.references(), "failed enqueue must roll back the lease");
        storage.release();
        assertEquals(0, storage.references());
    }

    @Test
    void dependencySubmissionRetainsResourcesUntilPrerequisitesSucceed() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage prerequisiteStorage = new CountingStorage();
        CountingStorage dependentStorage = new CountingStorage();

        var prerequisite = queue.submit(List.of(prerequisiteStorage), () -> "ready");
        var dependent = queue.submitAfter(
                List.of(dependentStorage), List.of(prerequisite), () -> "dependent");

        assertEquals(2, dependentStorage.references());
        assertEquals(ExecutionState.SUBMITTED, dependent.state());

        executor.runNext();
        assertEquals("ready", prerequisite.await());
        assertFalse(dependent.isDone());
        assertEquals(2, dependentStorage.references());

        executor.runNext();
        assertEquals("dependent", dependent.await());
        assertEquals(1, dependentStorage.references());

        prerequisiteStorage.release();
        dependentStorage.release();
    }

    @Test
    void dependencyFailureSkipsTaskAndReleasesRetainedResources() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage prerequisiteStorage = new CountingStorage();
        CountingStorage dependentStorage = new CountingStorage();
        IllegalStateException dependencyFailure = new IllegalStateException("prerequisite failed");
        AtomicInteger invocations = new AtomicInteger();

        var prerequisite = queue.submit(List.of(prerequisiteStorage), () -> {
            throw dependencyFailure;
        });
        var dependent = queue.submitAfter(
                List.of(dependentStorage), List.of(prerequisite), () -> {
                    invocations.incrementAndGet();
                    return "must not execute";
                });

        executor.runNext();

        CompletionException observed = assertThrows(CompletionException.class, dependent::await);
        assertSame(dependencyFailure, observed.getCause());
        assertEquals(0, invocations.get());
        assertEquals(ExecutionState.FAILED, dependent.state());
        assertEquals(1, dependentStorage.references());

        prerequisiteStorage.release();
        dependentStorage.release();
    }

    @Test
    void repeatedStorageArgumentsAreRetainedOnlyOncePerLease() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();

        var handle = queue.submit(List.of(storage, storage), () -> 42);

        assertEquals(2, storage.references());
        executor.runNext();
        assertEquals(42, handle.await());
        assertEquals(1, storage.references());
        storage.release();
    }


    @Test
    void cancellationWhileQueuedSkipsTaskAndReleasesLeaseWhenDequeued() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        AtomicInteger invocations = new AtomicInteger();

        var handle = queue.submitCancellable(List.of(storage), token -> {
            invocations.incrementAndGet();
            return "must not run";
        });

        assertTrue(handle.cancel());
        assertTrue(handle.isCancellationRequested());
        assertFalse(handle.isDone(), "requesting cancellation is not terminal");
        assertEquals(2, storage.references(), "queued work still owns its lease");

        executor.runNext();

        assertEquals(0, invocations.get());
        assertEquals(1, storage.references(), "queued runnable releases its lease when skipped");
        assertEquals(ExecutionState.CANCELLED, handle.state());
        assertTrue(handle.isDone());
        assertThrows(CancellationException.class, handle::await);
        assertFalse(handle.cancel(), "terminal cancellation cannot be requested again");
        storage.release();
    }

    @Test
    void cancellationWhileRunningIsCooperativeAndDoesNotReleaseStorageEarly() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        AtomicReference<tech.kayys.aljabr.spi.compute.ExecutionHandle<String>> handleRef =
                new AtomicReference<>();

        var handle = queue.submitCancellable(List.of(storage), token -> {
            assertEquals(ExecutionState.RUNNING, handleRef.get().state());
            assertTrue(handleRef.get().cancel());
            assertTrue(token.isCancellationRequested());
            assertEquals(2, storage.references(), "running task retains storage after cancellation request");
            return "task reached a safe exit";
        });
        handleRef.set(handle);

        executor.runNext();

        assertEquals(ExecutionState.CANCELLED, handle.state());
        assertEquals(1, storage.references(), "lease is released only after task exits");
        assertThrows(CancellationException.class, handle::await);
        storage.release();
    }

    @Test
    void tokenCheckpointThrowsCancellationExceptionAndCompletesAsCancelled() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        AtomicReference<tech.kayys.aljabr.spi.compute.ExecutionHandle<String>> handleRef =
                new AtomicReference<>();

        var handle = queue.submitCancellable(List.of(storage), token -> {
            assertTrue(handleRef.get().cancel());
            token.throwIfCancellationRequested();
            return "not reached";
        });
        handleRef.set(handle);
        executor.runNext();

        assertEquals(ExecutionState.CANCELLED, handle.state());
        assertThrows(CancellationException.class, handle::await);
        assertEquals(1, storage.references());
        storage.release();
    }

    @Test
    void cancellationAfterSuccessIsRejected() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        var handle = queue.submit(List.of(storage), () -> "done");

        executor.runNext();

        assertEquals("done", handle.await());
        assertFalse(handle.cancel());
        assertEquals(ExecutionState.SUCCEEDED, handle.state());
        assertFalse(handle.isCancellationRequested());
        storage.release();
    }

    @Test
    void repeatedCancellationRequestsDoNotCauseRepeatedRelease() {
        ManualExecutor executor = new ManualExecutor();
        CpuExecutionQueue queue = new CpuExecutionQueue(executor);
        CountingStorage storage = new CountingStorage();
        var handle = queue.submitCancellable(List.of(storage), token -> "unused");

        assertTrue(handle.cancel());
        assertTrue(handle.cancel());
        executor.runNext();

        assertEquals(ExecutionState.CANCELLED, handle.state());
        assertEquals(1, storage.references());
        storage.release();
        assertEquals(0, storage.references());
    }

    private static final class ManualExecutor implements Executor {
        private final Queue<Runnable> tasks = new ArrayDeque<>();

        @Override
        public void execute(Runnable command) {
            tasks.add(command);
        }

        private void runNext() {
            Runnable task = tasks.poll();
            if (task == null) {
                throw new AssertionError("No queued task");
            }
            task.run();
        }
    }

    private static final class CountingStorage implements TensorStorage {
        private final AtomicInteger references = new AtomicInteger(1);

        @Override
        public long sizeBytes() {
            return 4;
        }

        @Override
        public void retain() {
            int current;
            do {
                current = references.get();
                if (current <= 0) {
                    throw new IllegalStateException("storage is released");
                }
            } while (!references.compareAndSet(current, current + 1));
        }

        @Override
        public void release() {
            int remaining = references.decrementAndGet();
            if (remaining < 0) {
                references.incrementAndGet();
                throw new IllegalStateException("storage released too many times");
            }
        }

        private int references() {
            return references.get();
        }
    }
}
