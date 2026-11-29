package tech.kayys.aljabr.diffusion.video;

import static org.junit.jupiter.api.Assertions.*;

import java.util.AbstractList;
import java.util.Iterator;
import java.util.List;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

class VideoFrameBatchValueConsumerTest {

    @Test
    void processesLazyValuesBeforeRequestingTheNextValue() throws Exception {
        AtomicInteger nextCalls = new AtomicInteger();
        List<Integer> values = new AbstractList<>() {
            @Override
            public Integer get(int index) {
                return index;
            }

            @Override
            public int size() {
                return 3;
            }

            @Override
            public Iterator<Integer> iterator() {
                return new Iterator<>() {
                    private int index;

                    @Override
                    public boolean hasNext() {
                        return index < 3;
                    }

                    @Override
                    public Integer next() {
                        nextCalls.incrementAndGet();
                        return index++;
                    }
                };
            }
        };

        long completed = VideoFrameBatchValueConsumer.consume(values, value -> {
            assertEquals(value + 1, nextCalls.get(),
                    "the consumer must not request a later value during processing");
        });

        assertEquals(3, completed);
        assertEquals(3, nextCalls.get());
    }

    @Test
    void reportsCompletionAndProgressForOrdinaryNonCloseableValues() {
        List<Integer> processed = new java.util.ArrayList<>();
        List<VideoBatchProgress> progress = new java.util.ArrayList<>();
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                () -> false, OptionalLong.of(2), progress::add);

        VideoBatchProcessingResult result = VideoFrameBatchValueConsumer.consumeWithResult(
                List.of(10, 20), processed::add, context);

        assertTrue(result.completedNormally());
        assertEquals(2, result.completedBatches());
        assertEquals(List.of(10, 20), processed);
        assertEquals(List.of(
                new VideoBatchProgress(1, OptionalLong.of(2)),
                new VideoBatchProgress(2, OptionalLong.of(2))), progress);
    }

    @Test
    void cancellationStopsBeforeRequestingTheNextValue() {
        AtomicBoolean cancelled = new AtomicBoolean();
        AtomicInteger nextCalls = new AtomicInteger();
        Iterable<Integer> source = () -> new Iterator<>() {
            private int index;

            @Override
            public boolean hasNext() {
                return index < 3;
            }

            @Override
            public Integer next() {
                nextCalls.incrementAndGet();
                return index++;
            }
        };
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                cancelled::get, OptionalLong.empty(), ignored -> cancelled.set(true));

        VideoBatchProcessingResult result = VideoFrameBatchValueConsumer.consumeWithResult(
                source, ignored -> { }, context);

        assertTrue(result.wasCancelled());
        assertEquals(1, result.completedBatches());
        assertEquals(1, nextCalls.get());
    }

    @Test
    void capturesProcessorFailureWithoutCountingFailedValue() {
        IllegalStateException failure = new IllegalStateException("processing failed");

        VideoBatchProcessingResult result = VideoFrameBatchValueConsumer.consumeWithResult(
                List.of("first", "second"),
                value -> {
                    if (value.equals("second")) {
                        throw failure;
                    }
                });

        assertTrue(result.failed());
        assertEquals(1, result.completedBatches());
        assertSame(failure, result.failure().orElseThrow());
    }

    @Test
    void countsProcessedValueWhenProgressListenerFailsAfterward() {
        IllegalArgumentException failure = new IllegalArgumentException("progress failed");
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                () -> false, OptionalLong.empty(), ignored -> { throw failure; });

        VideoBatchProcessingResult result = VideoFrameBatchValueConsumer.consumeWithResult(
                List.of("value"), ignored -> { }, context);

        assertTrue(result.failed());
        assertEquals(1, result.completedBatches());
        assertSame(failure, result.failure().orElseThrow());
    }

    @Test
    void rejectsNullArgumentsBeforeStarting() {
        assertThrows(NullPointerException.class,
                () -> VideoFrameBatchValueConsumer.consumeWithResult(null, ignored -> { }));
        assertThrows(NullPointerException.class,
                () -> VideoFrameBatchValueConsumer.consumeWithResult(List.of(), null));
        assertThrows(NullPointerException.class,
                () -> VideoFrameBatchValueConsumer.consumeWithResult(
                        List.of(), ignored -> { }, null));
    }
}
