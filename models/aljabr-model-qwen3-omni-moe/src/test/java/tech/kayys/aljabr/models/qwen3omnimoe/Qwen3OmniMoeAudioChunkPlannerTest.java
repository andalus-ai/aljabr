package tech.kayys.aljabr.models.qwen3omnimoe;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeAudioChunkPlannerTest {

    private static Qwen3OmniMoeConfig.AudioEncoderConfig config() {
        return new Qwen3OmniMoeConfig.AudioEncoderConfig(
                1280, 32, 20, 5120, 128, 2048, 480, 500,
                50, 800, 1500, 0.0);
    }

    @Test
    void convolutionLengthMatchesThreeStrideTwoStages() {
        assertEquals(0, Qwen3OmniMoeAudioChunkPlanner.convolutionOutputLength(0));
        assertEquals(1, Qwen3OmniMoeAudioChunkPlanner.convolutionOutputLength(1));
        assertEquals(13, Qwen3OmniMoeAudioChunkPlanner.convolutionOutputLength(100));
        assertEquals(14, Qwen3OmniMoeAudioChunkPlanner.convolutionOutputLength(101));
        assertEquals(26, Qwen3OmniMoeAudioChunkPlanner.convolutionOutputLength(200));
    }

    @Test
    void plansOneFullChunkWithPublishedGeometry() {
        var plan = new Qwen3OmniMoeAudioChunkPlanner(config()).plan(100);

        assertEquals(13, plan.totalTokens());
        assertEquals(1, plan.chunks().size());
        assertEquals(100, plan.chunks().getFirst().paddedFrames());
        assertEquals(100, plan.chunks().getFirst().validFrames());
        assertArrayEquals(new int[] {13}, plan.chunkTokenLengths());
        assertArrayEquals(new int[] {0, 13}, plan.cumulativeAttentionLengths());
        assertArrayEquals(sequence(13), plan.validTokenIndices());
    }

    @Test
    void shortSamplePadsToItsLongestChunkRatherThanFullWindow() {
        var plan = new Qwen3OmniMoeAudioChunkPlanner(config()).plan(20);

        assertEquals(1, plan.chunks().size());
        assertEquals(20, plan.chunks().getFirst().paddedFrames());
        assertEquals(3, plan.paddedChunkTokens());
        assertEquals(24, plan.tokensPerAttentionWindow());
        assertArrayEquals(new int[] {0, 1, 2}, plan.validTokenIndices());
        assertArrayEquals(new int[] {0, 3}, plan.cumulativeAttentionLengths());
    }

    @Test
    void padsOnlyFinalChunkAndRetainsItsValidExtent() {
        var plan = new Qwen3OmniMoeAudioChunkPlanner(config()).plan(101);

        assertEquals(2, plan.chunks().size());
        assertEquals(100, plan.chunks().get(0).validFrames());
        assertEquals(1, plan.chunks().get(1).validFrames());
        assertEquals(100, plan.chunks().get(1).paddedFrames());
        assertEquals(13, plan.paddedChunkTokens());
        assertArrayEquals(new int[] {13, 1}, plan.chunkTokenLengths());
        assertArrayEquals(sequence(13, 26), plan.validTokenIndices());
    }

    @Test
    void splitsAttentionAtEightFixedChunks() {
        var plan = new Qwen3OmniMoeAudioChunkPlanner(config()).plan(900);

        assertEquals(117, plan.totalTokens());
        assertEquals(104, plan.tokensPerAttentionWindow());
        assertArrayEquals(new int[] {0, 104, 117}, plan.cumulativeAttentionLengths());
    }

    @Test
    void rejectsInputsBeyondPublishedSourcePositionLimit() {
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioChunkPlanner(config()).plan(12_000));
    }

    @Test
    void rejectsInferenceWindowsThatDoNotAlignToChunkGeometry() {
        var invalid = new Qwen3OmniMoeConfig.AudioEncoderConfig(
                1280, 32, 20, 5120, 128, 2048, 480, 500,
                50, 750, 1500, 0.0);
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioChunkPlanner(invalid));
    }

    private static int[] sequence(int endExclusive) {
        int[] values = new int[endExclusive];
        for (int i = 0; i < values.length; i++) values[i] = i;
        return values;
    }

    private static int[] sequence(int startInclusive, int endExclusive) {
        int[] values = new int[endExclusive - startInclusive];
        for (int i = 0; i < values.length; i++) values[i] = startInclusive + i;
        return values;
    }
}
