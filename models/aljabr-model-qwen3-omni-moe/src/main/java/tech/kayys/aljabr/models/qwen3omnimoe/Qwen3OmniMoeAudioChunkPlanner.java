package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Plans the checkpoint-defined audio feature chunking and attention windows.
 *
 * <p>Qwen3-Omni splits the Whisper log-Mel sequence into chunks of
 * {@code 2 * n_window} frames, pads chunks to the longest chunk in the
 * planned sample, and packs only
 * valid post-convolution positions. Attention boundaries are then emitted at
 * {@code n_window_infer} frame intervals. This class is a shape/sequence
 * planner; it does not perform DSP, convolution, or attention.</p>
 *
 * <p>The length equations mirror the three stride-2, padding-1 convolution
 * stages in the upstream Qwen3-Omni audio encoder.</p>
 */
public final class Qwen3OmniMoeAudioChunkPlanner {
    private final int chunkFrames;
    private final int fullChunkTokens;
    private final int chunksPerAttentionWindow;
    private final int maximumSourcePositions;

    public Qwen3OmniMoeAudioChunkPlanner(Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        this.chunkFrames = Math.multiplyExact(config.windowSize(), 2);
        if (config.inferenceWindowSize() % chunkFrames != 0) {
            throw new IllegalArgumentException(
                    "inferenceWindowSize must be a multiple of 2 * windowSize");
        }
        this.fullChunkTokens = convolutionStageOutputLength(chunkFrames);
        this.chunksPerAttentionWindow = config.inferenceWindowSize() / chunkFrames;
        this.maximumSourcePositions = config.maximumSourcePositions();
        if (fullChunkTokens <= 0 || chunksPerAttentionWindow <= 0) {
            throw new IllegalArgumentException("audio window geometry must produce positive token lengths");
        }
    }

    /**
     * Returns the checkpoint's chunk-aware output length for the default
     * 100-frame Qwen3-Omni chunk geometry (n_window=50).
     */
    public static int convolutionOutputLength(int inputFrames) {
        return convolutionOutputLength(inputFrames, 100);
    }

    /**
     * Returns the output length when each full input chunk is convolved
     * independently and a final partial chunk is padded before convolution.
     */
    public static int convolutionOutputLength(int inputFrames, int chunkFrames) {
        if (inputFrames < 0 || chunkFrames <= 0) {
            throw new IllegalArgumentException("inputFrames must be non-negative and chunkFrames must be positive");
        }
        int fullChunks = inputFrames / chunkFrames;
        int remainder = inputFrames % chunkFrames;
        return Math.addExact(Math.multiplyExact(fullChunks, convolutionStageOutputLength(chunkFrames)),
                convolutionStageOutputLength(remainder));
    }

    private static int convolutionStageOutputLength(int inputFrames) {
        int first = ceilDiv(inputFrames, 2);
        int second = ceilDiv(first, 2);
        return ceilDiv(second, 2);
    }

    /**
     * Plans one audio feature sequence. Input is the unpadded feature-frame
     * count from the feature extractor, not the number of PCM samples.
     */
    public AudioPlan plan(int featureFrames) {
        if (featureFrames <= 0) {
            throw new IllegalArgumentException("featureFrames must be positive");
        }
        int totalTokens = convolutionOutputLength(featureFrames, chunkFrames);
        // The upstream processor pads chunks to the longest chunk in this sample,
        // not unconditionally to the configured full chunk width.
        int paddedFrames = Math.min(featureFrames, chunkFrames);
        int paddedChunkTokens = convolutionStageOutputLength(paddedFrames);
        if (totalTokens > maximumSourcePositions) {
            throw new IllegalArgumentException("audio feature sequence produces " + totalTokens
                    + " positions, exceeding maximumSourcePositions=" + maximumSourcePositions);
        }

        int chunkCount = ceilDiv(featureFrames, chunkFrames);
        List<Chunk> chunks = new ArrayList<>(chunkCount);
        List<Integer> validIndices = new ArrayList<>(totalTokens);
        int[] tokenLengths = new int[chunkCount];
        int sourceFrameOffset = 0;
        int tokenOffset = 0;

        for (int index = 0; index < chunkCount; index++) {
            int validFrames = Math.min(chunkFrames, featureFrames - sourceFrameOffset);
            int validTokens = convolutionStageOutputLength(validFrames);
            if (validTokens > paddedChunkTokens) {
                throw new IllegalStateException("chunk token length exceeds padded convolution output");
            }
            chunks.add(new Chunk(index, sourceFrameOffset, validFrames, paddedFrames, validTokens));
            tokenLengths[index] = validTokens;
            for (int token = 0; token < validTokens; token++) {
                validIndices.add(index * paddedChunkTokens + token);
            }
            sourceFrameOffset += validFrames;
            tokenOffset += validTokens;
        }

        if (tokenOffset != totalTokens) {
            throw new IllegalStateException("chunk token lengths do not sum to total feature length");
        }

        int tokensPerAttentionWindow = Math.multiplyExact(
                paddedChunkTokens, chunksPerAttentionWindow);
        List<Integer> cumulative = new ArrayList<>();
        cumulative.add(0);
        int remaining = totalTokens;
        while (remaining > 0) {
            int windowTokens = Math.min(tokensPerAttentionWindow, remaining);
            cumulative.add(Math.addExact(cumulative.get(cumulative.size() - 1), windowTokens));
            remaining -= windowTokens;
        }

        return new AudioPlan(featureFrames, totalTokens, chunks, tokenLengths,
                validIndices.stream().mapToInt(Integer::intValue).toArray(),
                cumulative.stream().mapToInt(Integer::intValue).toArray(),
                chunkFrames, paddedChunkTokens, tokensPerAttentionWindow);
    }

    private static int ceilDiv(int value, int divisor) {
        return value == 0 ? 0 : 1 + (value - 1) / divisor;
    }

    /** One fixed-width input chunk and its unpadded valid extents. */
    public record Chunk(int index, int startFrame, int validFrames,
            int paddedFrames, int validTokens) {
        public Chunk {
            if (index < 0 || startFrame < 0 || validFrames <= 0
                    || paddedFrames < validFrames || validTokens <= 0) {
                throw new IllegalArgumentException("invalid audio chunk geometry");
            }
        }
    }

    /** Immutable sequence plan; valid indices address flattened [chunk][token] output. */
    public record AudioPlan(int featureFrames, int totalTokens, List<Chunk> chunks,
            int[] chunkTokenLengths, int[] validTokenIndices,
            int[] cumulativeAttentionLengths, int chunkFrames,
            int paddedChunkTokens, int tokensPerAttentionWindow) {
        public AudioPlan {
            if (featureFrames <= 0 || totalTokens <= 0 || chunkFrames <= 0
                    || paddedChunkTokens <= 0 || tokensPerAttentionWindow <= 0) {
                throw new IllegalArgumentException("invalid audio plan dimensions");
            }
            chunks = List.copyOf(Objects.requireNonNull(chunks, "chunks"));
            chunkTokenLengths = Objects.requireNonNull(chunkTokenLengths, "chunkTokenLengths").clone();
            validTokenIndices = Objects.requireNonNull(validTokenIndices, "validTokenIndices").clone();
            cumulativeAttentionLengths = Objects.requireNonNull(
                    cumulativeAttentionLengths, "cumulativeAttentionLengths").clone();
            if (chunks.isEmpty() || chunks.size() != chunkTokenLengths.length
                    || totalTokens != validTokenIndices.length
                    || cumulativeAttentionLengths.length < 2
                    || cumulativeAttentionLengths[0] != 0
                    || cumulativeAttentionLengths[cumulativeAttentionLengths.length - 1] != totalTokens) {
                throw new IllegalArgumentException("audio plan collections are inconsistent");
            }
        }
        @Override public int[] chunkTokenLengths() { return chunkTokenLengths.clone(); }
        @Override public int[] validTokenIndices() { return validTokenIndices.clone(); }
        @Override public int[] cumulativeAttentionLengths() { return cumulativeAttentionLengths.clone(); }
    }
}
