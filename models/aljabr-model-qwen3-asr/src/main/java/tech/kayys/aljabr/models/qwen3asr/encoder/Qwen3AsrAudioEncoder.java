package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

/**
 * Scalar reference assembly for one Qwen3-ASR audio sample.
 *
 * <p>Each convolution input is padded to a fixed 2 * windowFrames chunk.
 * Positional indices restart per chunk; only valid convolution outputs are
 * packed. Transformer attention boundaries isolate inference windows.
 * The supplied output head owns post LayerNorm and the checkpoint projector.</p>
 *
 * <p>This is an orchestration/reference path, not a production kernel path.
 * Production implementations should preserve this contract while lowering
 * stages to Aljabr tensors and backend operations.</p>
 */
public final class Qwen3AsrAudioEncoder {
    private final Qwen3AsrConfig.AudioEncoderConfig config;
    private final Qwen3AsrConv2dFrontend convolution;
    private final Qwen3AsrSinusoidalPositionEmbedding positions;
    private final List<Qwen3AsrAudioEncoderLayer> layers;
    private final OutputHead outputHead;
    private final int melFramesPerChunk;
    private final int chunksPerAttentionWindow;

    public Qwen3AsrAudioEncoder(
            Qwen3AsrConfig.AudioEncoderConfig config,
            Qwen3AsrConv2dFrontend convolution,
            Qwen3AsrSinusoidalPositionEmbedding positions,
            List<Qwen3AsrAudioEncoderLayer> layers,
            OutputHead outputHead) {
        this.config = Objects.requireNonNull(config, "config");
        this.convolution = Objects.requireNonNull(convolution, "convolution");
        this.positions = Objects.requireNonNull(positions, "positions");
        this.layers = List.copyOf(Objects.requireNonNull(layers, "layers"));
        this.outputHead = Objects.requireNonNull(outputHead, "outputHead");
        this.melFramesPerChunk = Math.multiplyExact(config.windowFrames(), 2);
        this.chunksPerAttentionWindow = config.inferenceWindowFrames() / melFramesPerChunk;
        int expectedPositions = Qwen3AsrEncoderPlan.convolutionOutputLength(melFramesPerChunk);
        if (positions.length() != expectedPositions || positions.channels() != config.modelDimension()) {
            throw new IllegalArgumentException("position embedding geometry does not match audio encoder config");
        }
        if (this.layers.size() != config.layers()) {
            throw new IllegalArgumentException("expected " + config.layers() + " acoustic transformer layers");
        }
    }

    /**
     * Encodes one log-Mel sample.
     *
     * @param logMel input in [numMelBins][paddedFrames] layout
     * @param validMelFrames number of non-padding frames, in (0, paddedFrames]
     * @return projected audio states and the packed attention boundaries
     */
    public EncoderOutput compute(float[][] logMel, int validMelFrames) {
        validateInput(logMel, validMelFrames);
        int paddedFrameCount = logMel[0].length;
        int chunkCount = ceilDiv(paddedFrameCount, melFramesPerChunk);
        List<float[]> packedRows = new ArrayList<>();
        List<Integer> boundaries = new ArrayList<>();
        List<Integer> validChunkTokenCounts = new ArrayList<>();
        boundaries.add(0);

        for (int chunk = 0; chunk < chunkCount; chunk++) {
            int start = chunk * melFramesPerChunk;
            int validFrames = Math.max(0, Math.min(melFramesPerChunk, validMelFrames - start));
            if (validFrames == 0) break;

            float[][] fixedChunk = new float[config.numMelBins()][melFramesPerChunk];
            for (int mel = 0; mel < config.numMelBins(); mel++) {
                int available = Math.max(0, Math.min(melFramesPerChunk, paddedFrameCount - start));
                if (available > 0) {
                    System.arraycopy(logMel[mel], start, fixedChunk[mel], 0, available);
                }
            }

            float[][] convolved = convolution.compute(fixedChunk);
            float[][] positioned = positions.addToChunk(convolved);
            int validTokens = Qwen3AsrEncoderPlan.convolutionOutputLength(validFrames);
            if (validTokens > positioned.length) {
                throw new IllegalStateException("valid convolution length exceeds padded chunk output");
            }
            for (int token = 0; token < validTokens; token++) {
                packedRows.add(positioned[token]);
            }
            validChunkTokenCounts.add(validTokens);

            boolean windowComplete = (chunk + 1) % chunksPerAttentionWindow == 0;
            boolean finalValidChunk = start + melFramesPerChunk >= validMelFrames;
            if (windowComplete || finalValidChunk) {
                boundaries.add(packedRows.size());
            }
        }

        if (packedRows.isEmpty()) {
            throw new IllegalArgumentException("validMelFrames produced no acoustic tokens");
        }
        float[][] hiddenStates = packedRows.toArray(float[][]::new);
        int[] cumulativeLengths = boundaries.stream().mapToInt(Integer::intValue).toArray();
        for (Qwen3AsrAudioEncoderLayer layer : layers) {
            hiddenStates = layer.compute(hiddenStates, cumulativeLengths);
        }
        float[][] projected = outputHead.apply(hiddenStates);
        validateProjected(projected, hiddenStates.length);
        return new EncoderOutput(projected, cumulativeLengths,
                validChunkTokenCounts.stream().mapToInt(Integer::intValue).toArray());
    }

    private void validateInput(float[][] input, int validFrames) {
        if (input == null || input.length != config.numMelBins() || input[0] == null
                || input[0].length == 0) {
            throw new IllegalArgumentException("logMel must have shape [numMelBins][paddedFrames]");
        }
        int paddedFrames = input[0].length;
        if (validFrames <= 0 || validFrames > paddedFrames) {
            throw new IllegalArgumentException("validMelFrames must be in (0, paddedFrames]");
        }
        if (paddedFrames % melFramesPerChunk != 0) {
            throw new IllegalArgumentException("padded frame count must be a multiple of " + melFramesPerChunk);
        }
        for (int mel = 0; mel < input.length; mel++) {
            if (input[mel] == null || input[mel].length != paddedFrames) {
                throw new IllegalArgumentException("logMel must be rectangular");
            }
            for (float value : input[mel]) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("logMel must contain finite values");
                }
            }
        }
    }

    private void validateProjected(float[][] projected, int expectedTokens) {
        if (projected == null || projected.length != expectedTokens) {
            throw new IllegalStateException("output head must preserve the acoustic token count");
        }
        for (float[] row : projected) {
            if (row == null || row.length != config.outputDimension()) {
                throw new IllegalStateException("output head must produce width " + config.outputDimension());
            }
            for (float value : row) {
                if (!Float.isFinite(value)) {
                    throw new IllegalStateException("output head produced a non-finite value");
                }
            }
        }
    }

    private static int ceilDiv(int value, int divisor) {
        return 1 + (value - 1) / divisor;
    }

    /** Performs post LayerNorm, projection, activation, and final projection. */
    @FunctionalInterface
    public interface OutputHead {
        float[][] apply(float[][] encodedHiddenStates);
    }

    /** Output token states plus packed attention boundaries, all in token order. */
    public record EncoderOutput(
            float[][] hiddenStates,
            int[] cumulativeSequenceLengths,
            int[] validChunkTokenCounts) {
        public EncoderOutput {
            Objects.requireNonNull(hiddenStates, "hiddenStates");
            cumulativeSequenceLengths = cumulativeSequenceLengths.clone();
            validChunkTokenCounts = validChunkTokenCounts.clone();
        }

        @Override
        public int[] cumulativeSequenceLengths() {
            return cumulativeSequenceLengths.clone();
        }

        @Override
        public int[] validChunkTokenCounts() {
            return validChunkTokenCounts.clone();
        }
    }
}
