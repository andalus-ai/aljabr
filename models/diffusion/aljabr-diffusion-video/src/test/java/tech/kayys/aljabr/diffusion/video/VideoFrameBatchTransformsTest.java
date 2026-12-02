package tech.kayys.aljabr.diffusion.video;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Instant;
import java.util.List;

import org.junit.jupiter.api.Test;

class VideoFrameBatchTransformsTest {
    private static final Instant START = Instant.parse("2026-11-27T10:00:00Z");

    private static VideoFrameBatch batch() {
        var frame = new VideoFrameConditioningData("video", 3, START,
                new DecodedVideoFrame(2, 1, 2, DecodedVideoFrame.Layout.HWC,
                        new float[] {1, 3, 2, 5}));
        return VideoFrameBatchPacker.pack(VideoFrameSequence.of(List.of(frame)),
                VideoFrameBatchLayout.THWC);
    }

    @Test
    void convertsLayoutWithoutChangingLogicalValuesOrMetadata() {
        VideoFrameBatch source = batch();
        VideoFrameBatch converted = VideoFrameBatchTransforms
                .toLayout(VideoFrameBatchLayout.TCHW).apply(source);

        assertEquals(VideoFrameBatchLayout.TCHW, converted.layout());
        assertArrayEquals(new float[] {1, 2, 3, 5}, converted.values());
        assertEquals(source.metadata(), converted.metadata());
        assertEquals(source.valueAt(0, 0, 1, 1), converted.valueAt(0, 0, 1, 1));
        assertEquals(VideoFrameBatchLayout.THWC, source.layout());
    }

    @Test
    void normalizesPerChannelAndPreservesMetadata() {
        VideoFrameBatch source = batch();
        float[] mean = {1, 1};
        float[] deviation = {2, 4};

        VideoFrameBatch normalized = VideoFrameBatchTransforms
                .normalize(mean, deviation).apply(source);
        mean[0] = 100;
        deviation[1] = 100;

        assertArrayEquals(new float[] {0, 0.5f, 0.5f, 1f}, normalized.values());
        assertEquals(source.metadata(), normalized.metadata());
        assertArrayEquals(new float[] {1, 3, 2, 5}, source.values());
    }

    @Test
    void composesTransformsInDeclarationOrder() {
        VideoFrameBatch result = VideoFrameBatchTransforms.compose(
                VideoFrameBatchTransforms.affine(2, 1),
                VideoFrameBatchTransforms.affine(3, -1)).apply(batch());

        assertArrayEquals(new float[] {8, 20, 14, 32}, result.values());
    }

    @Test
    void noOpLayoutConversionReturnsSameImmutableValue() {
        VideoFrameBatch source = batch();
        assertSame(source, VideoFrameBatchTransforms.toLayout(source.layout()).apply(source));
    }

    @Test
    void rejectsInvalidNormalizationAndNonFiniteOutput() {
        assertThrows(IllegalArgumentException.class,
                () -> VideoFrameBatchTransforms.normalize(new float[] {0}, new float[] {1}));
        assertThrows(IllegalArgumentException.class,
                () -> VideoFrameBatchTransforms.normalize(new float[] {0, 0}, new float[] {1, 0}));
        assertThrows(IllegalArgumentException.class,
                () -> VideoFrameBatchTransforms.affine(Float.NaN, 0));
        assertThrows(IllegalArgumentException.class,
                () -> VideoFrameBatchTransforms.affine(Float.MAX_VALUE, 0).apply(batch()));
    }

    @Test
    void rejectsChannelMismatchAndNullCompositionResults() {
        assertThrows(IllegalArgumentException.class,
                () -> VideoFrameBatchTransforms.normalize(new float[] {0}, new float[] {1}).apply(batch()));
        assertThrows(NullPointerException.class,
                () -> VideoFrameBatchTransforms.compose(input -> null).apply(batch()));
    }
}
