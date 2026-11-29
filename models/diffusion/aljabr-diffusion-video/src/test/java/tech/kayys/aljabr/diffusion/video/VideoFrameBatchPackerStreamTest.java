package tech.kayys.aljabr.diffusion.video;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;

class VideoFrameBatchPackerStreamTest {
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
    void packsOnlyWhenNextBatchIsRequested() {
        Iterable<VideoFrameBatch> batches = VideoFrameBatchPacker.stream(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC);
        var iterator = batches.iterator();

        assertTrue(iterator.hasNext());
        VideoFrameBatch first = iterator.next();
        assertEquals(2, first.frameCount());
        assertEquals(0f, first.valueAt(0, 0, 0, 0));
        assertEquals(1f, first.valueAt(1, 0, 0, 0));

        VideoFrameBatch second = iterator.next();
        assertEquals(2, second.frameCount());
        assertEquals(2f, second.valueAt(0, 0, 0, 0));
        assertEquals(3f, second.valueAt(1, 0, 0, 0));

        VideoFrameBatch tail = iterator.next();
        assertEquals(1, tail.frameCount());
        assertEquals(4f, tail.valueAt(0, 0, 0, 0));
        assertFalse(iterator.hasNext());
    }

    @Test
    void appliesTailPolicyAndPreservesFrameProvenance() {
        Iterable<VideoFrameBatch> batches = VideoFrameBatchPacker.stream(
                sequence(5), 2, VideoFrameSequenceChunker.TailPolicy.DROP_PARTIAL,
                VideoFrameBatchLayout.TCHW);

        List<VideoFrameBatch> collected = new ArrayList<>();
        batches.forEach(collected::add);

        assertEquals(2, collected.size());
        assertEquals(VideoFrameBatchLayout.TCHW, collected.get(0).layout());
        assertEquals(List.of(
                new VideoFrameBatchMetadata("video", 2, START.plusMillis(80)),
                new VideoFrameBatchMetadata("video", 3, START.plusMillis(120))),
                collected.get(1).metadata());
    }

    @Test
    void iteratorsAreIndependentAndProduceIndependentOwnedBuffers() {
        Iterable<VideoFrameBatch> batches = VideoFrameBatchPacker.stream(
                sequence(4), 2, VideoFrameSequenceChunker.TailPolicy.DROP_PARTIAL,
                VideoFrameBatchLayout.THWC);

        VideoFrameBatch firstPass = batches.iterator().next();
        VideoFrameBatch secondPass = batches.iterator().next();

        assertNotSame(firstPass, secondPass);
        assertArrayEquals(firstPass.values(), secondPass.values());
    }

    @Test
    void rejectsInvalidStreamConfigurationEagerly() {
        assertThrows(NullPointerException.class, () -> VideoFrameBatchPacker.stream(
                sequence(2), 1, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL, null));
        assertThrows(IllegalArgumentException.class, () -> VideoFrameBatchPacker.stream(
                sequence(2), 0, VideoFrameSequenceChunker.TailPolicy.INCLUDE_PARTIAL,
                VideoFrameBatchLayout.THWC));
    }
}
