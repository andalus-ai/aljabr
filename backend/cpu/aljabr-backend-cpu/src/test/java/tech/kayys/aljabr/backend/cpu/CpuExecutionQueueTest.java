package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayDeque;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicInteger;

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
