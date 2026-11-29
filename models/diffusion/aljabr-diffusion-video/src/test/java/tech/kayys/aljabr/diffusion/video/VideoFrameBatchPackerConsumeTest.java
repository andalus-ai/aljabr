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

class VideoFrameBatchPackerConsumeTest {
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

    @Test
    void consumesPackedChunksInOrderWithoutMaterializingAllBatches() throws Exception {
        List<List<Float>> seen = new ArrayList<>();

        long completed = VideoFrameBatchPacker.consume(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC,
                batch -> seen.add(IntStream.range(0, batch.frameCount())
                        .mapToObj(index -> batch.valueAt(index, 0, 0, 0))
                        .toList()));

        assertEquals(3, completed);
        assertEquals(List.of(List.of(0f, 1f), List.of(2f, 3f), List.of(4f)), seen);
    }

    @Test
    void appliesTailPolicyAndReportsProgress() {
        List<Integer> sizes = new ArrayList<>();
        List<VideoBatchProgress> progress = new ArrayList<>();
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                () -> false, OptionalLong.of(2), progress::add);

        VideoBatchProcessingResult result = VideoFrameBatchPacker.consumeWithResult(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.DROP_PARTIAL,
                VideoFrameBatchLayout.TCHW,
                batch -> sizes.add(batch.frameCount()), context);

        assertTrue(result.completedNormally());
        assertEquals(2, result.completedBatches());
        assertEquals(List.of(2, 2), sizes);
        assertEquals(List.of(
                new VideoBatchProgress(1, OptionalLong.of(2)),
                new VideoBatchProgress(2, OptionalLong.of(2))), progress);
    }

    @Test
    void cancellationStopsBeforePackingAndProcessingAnotherChunk() {
        AtomicBoolean cancelled = new AtomicBoolean();
        AtomicInteger processed = new AtomicInteger();
        VideoBatchProcessingContext context = VideoBatchProcessingContext.create(
                cancelled::get, OptionalLong.empty(), ignored -> cancelled.set(true));

        VideoBatchProcessingResult result = VideoFrameBatchPacker.consumeWithResult(
                sequence(6), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC, ignored -> processed.incrementAndGet(), context);

        assertTrue(result.wasCancelled());
        assertEquals(1, result.completedBatches());
        assertEquals(1, processed.get());
    }

    @Test
    void capturesPackingFailureAsFailedOutcome() {
        VideoFrameSequence inconsistent = VideoFrameSequence.of(List.of(
                new VideoFrameConditioningData("video", 0, START,
                        new DecodedVideoFrame(1, 1, 1, DecodedVideoFrame.Layout.HWC,
                                new float[] {1})),
                new VideoFrameConditioningData("video", 1, START.plusMillis(40),
                        new DecodedVideoFrame(2, 1, 1, DecodedVideoFrame.Layout.HWC,
                                new float[] {2, 3}))));

        VideoBatchProcessingResult result = VideoFrameBatchPacker.consumeWithResult(
                inconsistent, 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC, ignored -> fail("processor must not run"));

        assertTrue(result.failed());
        assertEquals(0, result.completedBatches());
        assertInstanceOf(IllegalArgumentException.class, result.failure().orElseThrow());
    }

    @Test
    void rejectsInvalidConfigurationBeforeProcessing() {
        assertThrows(IllegalArgumentException.class, () -> VideoFrameBatchPacker.consumeWithResult(
                sequence(2), 0, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC, ignored -> { }));
        assertThrows(NullPointerException.class, () -> VideoFrameBatchPacker.consumeWithResult(
                sequence(2), 1, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                null, ignored -> { }));
        assertThrows(NullPointerException.class, () -> VideoFrameBatchPacker.consumeWithResult(
                sequence(2), 1, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC, null));
    }
}
