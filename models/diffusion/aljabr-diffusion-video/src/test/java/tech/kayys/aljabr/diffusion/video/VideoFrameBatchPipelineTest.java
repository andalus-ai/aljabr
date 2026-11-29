package tech.kayys.aljabr.diffusion.video;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;

class VideoFrameBatchPipelineTest {
    private static final Instant START = Instant.parse("2026-11-27T10:00:00Z");

    private static VideoFrameSequence sequence(int count) {
        List<VideoFrameConditioningData> frames = IntStream.range(0, count)
                .mapToObj(index -> new VideoFrameConditioningData(
                        "video", index, START.plusMillis(index * 40L),
                        new DecodedVideoFrame(1, 1, 1, DecodedVideoFrame.Layout.HWC,
                                new float[] {index})))
                .toList();
        return VideoFrameSequence.of(frames);
    }

    private static final class TestBatch implements AutoCloseable {
        private final int start;
        private final int frameCount;
        private boolean closed;

        private TestBatch(VideoFrameSequence chunk) {
            this.start = chunk.firstFrame().sequenceIndex();
            this.frameCount = chunk.frameCount();
        }

        @Override
        public void close() {
            closed = true;
        }
    }

    @Test
    void composesPackingProcessingAndCloseBeforeNextPack() {
        List<Integer> processedStarts = new ArrayList<>();
        AtomicInteger packed = new AtomicInteger();
        List<TestBatch> batches = new ArrayList<>();

        VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                chunk -> {
                    packed.incrementAndGet();
                    TestBatch previous = batches.isEmpty() ? null : batches.get(batches.size() - 1);
                    if (previous != null) {
                        assertTrue(previous.closed, "previous batch must be closed before next packing");
                    }
                    TestBatch batch = new TestBatch(chunk);
                    batches.add(batch);
                    return batch;
                },
                batch -> processedStarts.add(batch.start));

        assertEquals(VideoBatchProcessingResult.Outcome.COMPLETED, result.outcome());
        assertEquals(3, result.completedBatches());
        assertEquals(List.of(0, 2, 4), processedStarts);
        assertEquals(3, packed.get());
        assertTrue(batches.stream().allMatch(batch -> batch.closed));
    }

    @Test
    void honorsDropPartialTailPolicy() {
        VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.DROP_PARTIAL,
                TestBatch::new, ignored -> { });

        assertTrue(result.completedNormally());
        assertEquals(2, result.completedBatches());
    }

    @Test
    void cancellationStopsBeforePackingAnotherChunkAndReportsProgress() {
        AtomicBoolean cancelled = new AtomicBoolean();
        AtomicInteger packed = new AtomicInteger();
        List<VideoBatchProgress> progress = new ArrayList<>();
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                cancelled::get, OptionalLong.empty(), update -> {
                    progress.add(update);
                    cancelled.set(true);
                });

        VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
                sequence(6), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                chunk -> {
                    packed.incrementAndGet();
                    return new TestBatch(chunk);
                },
                ignored -> { }, context);

        assertTrue(result.wasCancelled());
        assertEquals(1, result.completedBatches());
        assertEquals(1, packed.get());
        assertEquals(List.of(new VideoBatchProgress(1, OptionalLong.empty())), progress);
    }

    @Test
    void capturesPackingFailureAsFailedOutcome() {
        IllegalStateException failure = new IllegalStateException("packing failed");

        VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
                sequence(3), 1, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                chunk -> {
                    if (chunk.firstFrame().sequenceIndex() == 1) {
                        throw failure;
                    }
                    return new TestBatch(chunk);
                },
                ignored -> { });

        assertTrue(result.failed());
        assertEquals(1, result.completedBatches());
        assertSame(failure, result.failure().orElseThrow());
    }

    @Test
    void capturesProcessorFailureAndStillClosesCurrentBatch() {
        IllegalArgumentException failure = new IllegalArgumentException("processing failed");
        List<TestBatch> batches = new ArrayList<>();

        VideoBatchProcessingResult result = VideoFrameBatchPipeline.run(
                sequence(4), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                chunk -> {
                    TestBatch batch = new TestBatch(chunk);
                    batches.add(batch);
                    return batch;
                },
                batch -> {
                    if (batch.start == 2) {
                        throw failure;
                    }
                });

        assertTrue(result.failed());
        assertEquals(1, result.completedBatches());
        assertSame(failure, result.failure().orElseThrow());
        assertTrue(batches.stream().allMatch(batch -> batch.closed));
    }

    @Test
    void validatesConfigurationBeforeStarting() {
        assertThrows(IllegalArgumentException.class, () -> VideoFrameBatchPipeline.run(
                sequence(2), 0, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                TestBatch::new, ignored -> { }));
        assertThrows(NullPointerException.class, () -> VideoFrameBatchPipeline.run(
                sequence(2), 1, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                null, ignored -> { }));
    }
}
