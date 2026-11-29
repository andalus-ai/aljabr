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

class CpuExecutionDependencyTest {

    @Test
    void dependentRunsOnItsOwnExecutorOnlyAfterEveryDependencySucceeds() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        ManualExecutor secondUpstreamExecutor = new ManualExecutor();
        ManualExecutor dependentExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        CpuExecutionQueue secondUpstreamQueue = new CpuExecutionQueue(secondUpstreamExecutor);
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(dependentExecutor);
        CountingStorage dependentStorage = new CountingStorage();

        var first = upstreamQueue.submit(List.of(), () -> "first");
        var second = secondUpstreamQueue.submit(List.of(), () -> "second");
        AtomicInteger executions = new AtomicInteger();
        var dependent = dependentQueue.submitAfter(
                List.of(dependentStorage), List.of(first, second),
                () -> executions.incrementAndGet());

        assertEquals(ExecutionState.SUBMITTED, dependent.state());
        assertEquals(2, dependentStorage.references());
        assertFalse(dependent.isDone());
        assertEquals(0, dependentExecutor.size());

        upstreamExecutor.runNext();
        assertEquals(0, dependentExecutor.size(), "one successful dependency is not enough");

        secondUpstreamExecutor.runNext();
        assertEquals(1, dependentExecutor.size());
        assertEquals(0, executions.get(), "dependency completion must schedule, not run inline");

        dependentExecutor.runNext();
        assertEquals(1, dependent.await());
        assertEquals(1, executions.get());
        assertEquals(1, dependentStorage.references(), "dependent lease released after execution");
        dependentStorage.release();
    }

    @Test
    void upstreamFailureSkipsDependentTaskAndReleasesItsResources() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        ManualExecutor dependentExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(dependentExecutor);
        CountingStorage dependentStorage = new CountingStorage();
        IllegalArgumentException upstreamFailure = new IllegalArgumentException("producer failed");
        AtomicInteger executions = new AtomicInteger();

        var upstream = upstreamQueue.submit(List.of(), () -> {
            throw upstreamFailure;
        });
        var dependent = dependentQueue.submitAfter(
                List.of(dependentStorage), List.of(upstream),
                () -> executions.incrementAndGet());

        upstreamExecutor.runNext();

        assertEquals(0, dependentExecutor.size(), "failed prerequisites must not enqueue work");
        assertEquals(0, executions.get());
        assertEquals(ExecutionState.FAILED, dependent.state());
        CompletionException observed = assertThrows(CompletionException.class, dependent::await);
        assertSame(upstreamFailure, observed.getCause());
        assertEquals(1, dependentStorage.references(), "dependent lease must be released");
        dependentStorage.release();
    }

    @Test
    void dependencyCompletionExecutorRejectionFailsHandleAndReleasesResources() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        Executor rejectingExecutor = command -> {
            throw new RejectedExecutionException("dependent queue closed");
        };
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(rejectingExecutor);
        CountingStorage dependentStorage = new CountingStorage();

        var upstream = upstreamQueue.submit(List.of(), () -> 7);
        var dependent = dependentQueue.submitAfter(
                List.of(dependentStorage), List.of(upstream), () -> 9);

        assertEquals(2, dependentStorage.references());
        upstreamExecutor.runNext();

        CompletionException observed = assertThrows(CompletionException.class, dependent::await);
        assertTrue(observed.getCause() instanceof RejectedExecutionException);
        assertEquals(ExecutionState.FAILED, dependent.state());
        assertEquals(1, dependentStorage.references());
        dependentStorage.release();
    }

    @Test
    void alreadyCompletedDependencySchedulesDependentWithoutBlocking() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        ManualExecutor dependentExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(dependentExecutor);

        var upstream = upstreamQueue.submit(List.of(), () -> 3);
        upstreamExecutor.runNext();

        var dependent = dependentQueue.submitAfter(List.of(), List.of(upstream), () -> 4);
        assertEquals(1, dependentExecutor.size());
        assertFalse(dependent.isDone());
        dependentExecutor.runNext();
        assertEquals(4, dependent.await());
    }

    @Test
    void cancelledPrerequisiteCancelsDependentAndReleasesItsLease() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        ManualExecutor dependentExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(dependentExecutor);
        CountingStorage dependentStorage = new CountingStorage();

        var upstream = upstreamQueue.submitCancellable(List.of(), token -> "not run");
        var dependent = dependentQueue.submitAfter(
                List.of(dependentStorage), List.of(upstream), () -> "must not run");

        assertTrue(upstream.cancel());
        upstreamExecutor.runNext();

        assertEquals(ExecutionState.CANCELLED, upstream.state());
        assertEquals(ExecutionState.CANCELLED, dependent.state());
        assertThrows(java.util.concurrent.CancellationException.class, dependent::await);
        assertEquals(1, dependentStorage.references());
        assertEquals(0, dependentExecutor.size());
        dependentStorage.release();
    }

    @Test
    void cancellationWhileWaitingSkipsScheduledTaskWithoutEarlyRelease() {
        ManualExecutor upstreamExecutor = new ManualExecutor();
        ManualExecutor dependentExecutor = new ManualExecutor();
        CpuExecutionQueue upstreamQueue = new CpuExecutionQueue(upstreamExecutor);
        CpuExecutionQueue dependentQueue = new CpuExecutionQueue(dependentExecutor);
        CountingStorage dependentStorage = new CountingStorage();
        AtomicInteger invocations = new AtomicInteger();

        var upstream = upstreamQueue.submit(List.of(), () -> "ready");
        var dependent = dependentQueue.submitAfter(
                List.of(dependentStorage), List.of(upstream),
                () -> invocations.incrementAndGet());

        assertTrue(dependent.cancel());
        assertEquals(2, dependentStorage.references(),
                "waiting operation keeps its lease until its scheduled skip is observed");

        upstreamExecutor.runNext();
        assertEquals(1, dependentExecutor.size());
        assertEquals(2, dependentStorage.references());

        dependentExecutor.runNext();

        assertEquals(0, invocations.get());
        assertEquals(ExecutionState.CANCELLED, dependent.state());
        assertEquals(1, dependentStorage.references());
        dependentStorage.release();
    }

    private static final class ManualExecutor implements Executor {
        private final Queue<Runnable> tasks = new ArrayDeque<>();

        @Override
        public void execute(Runnable command) {
            tasks.add(command);
        }

        private int size() {
            return tasks.size();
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
