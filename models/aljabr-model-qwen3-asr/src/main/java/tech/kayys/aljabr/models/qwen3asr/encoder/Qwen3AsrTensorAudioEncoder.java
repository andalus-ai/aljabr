package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.audio.encoder.AudioEncoderPipeline;
import tech.kayys.aljabr.audio.encoder.AudioEncoderStage;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/**
 * End-to-end tensor-backed Qwen3-ASR acoustic encoder.
 *
 * <p>Fixed-width convolution chunks are subsampled independently, receive
 * chunk-reset sinusoidal positions, and are packed into attention windows.
 * Transformer layers preserve those boundaries. The final post-normalization
 * and projector remain tensor operations. The caller supplies model-facing
 * log-Mel features; audio decoding and codec handling belong to Suling.</p>
 *
 * <p>Model-specific preprocessing and chunk geometry remain here. The tensor
 * stage sequence and intermediate tensor lifetime are delegated to Aljabr's
 * reusable audio-encoder pipeline.</p>
 *
 * <p>This instance owns the subsampler, transformer layers, and output head.
 * Close it to release their retained checkpoint tensor handles.</p>
 */
public final class Qwen3AsrTensorAudioEncoder implements AutoCloseable {
    private final AudioEncoderConfig config;
    private final ComputeBackend backend;
    private final Qwen3AsrConvSubsampler subsampler;
    private final List<Qwen3AsrTensorAudioEncoderLayer> layers;
    private final Qwen3AsrTensorAudioEncoderOutputHead outputHead;
    private final AudioEncoderPipeline<EncoderContext> pipeline;
    private final int melFramesPerChunk;
    private final int encodedFramesPerChunk;
    private final int chunksPerAttentionWindow;
    private final float[] positionTable;

    Qwen3AsrTensorAudioEncoder(
            AudioEncoderConfig config,
            ComputeBackend backend,
            Qwen3AsrConvSubsampler subsampler,
            List<Qwen3AsrTensorAudioEncoderLayer> layers,
            Qwen3AsrTensorAudioEncoderOutputHead outputHead) {
        this.config = Objects.requireNonNull(config, "config");
        this.backend = Objects.requireNonNull(backend, "backend");
        this.subsampler = Objects.requireNonNull(subsampler, "subsampler");
        this.layers = List.copyOf(Objects.requireNonNull(layers, "layers"));
        this.outputHead = Objects.requireNonNull(outputHead, "outputHead");
        melFramesPerChunk = Math.multiplyExact(config.windowFrames(), 2);
        encodedFramesPerChunk = Math.toIntExact(subsampler.encodedFrames());
        chunksPerAttentionWindow = config.inferenceWindowFrames() / melFramesPerChunk;
        if (this.layers.size() != config.layers()) {
            throw new IllegalArgumentException("expected " + config.layers() + " acoustic transformer layers");
        }
        if (chunksPerAttentionWindow <= 0) {
            throw new IllegalArgumentException("attention window must contain at least one convolution chunk");
        }
        Qwen3AsrSinusoidalPositionEmbedding positions =
                Qwen3AsrSinusoidalPositionEmbedding.from(config);
        if (positions.length() != encodedFramesPerChunk
                || positions.channels() != config.modelDimension()) {
            throw new IllegalArgumentException("position embedding geometry does not match subsampler output");
        }
        float[][] rows = positions.positions(encodedFramesPerChunk);
        positionTable = new float[Math.multiplyExact(encodedFramesPerChunk, config.modelDimension())];
        for (int row = 0; row < rows.length; row++) {
            System.arraycopy(rows[row], 0, positionTable,
                    row * config.modelDimension(), config.modelDimension());
        }
        pipeline = createPipeline();
    }

    /**
     * Encodes one padded log-Mel sample.
     *
     * @param logMel [numMelBins, paddedFrames], with finite values
     * @param validMelFrames number of non-padding frames in (0, paddedFrames]
     * @return caller-owned output record; close it to release its tensor
     */
    public EncoderOutput compute(float[][] logMel, int validMelFrames) {
        int paddedFrames = validateInput(logMel, validMelFrames);
        int chunkCount = ceilDiv(validMelFrames, melFramesPerChunk);
        int[] boundaries = attentionBoundaries(validMelFrames, chunkCount);
        int[] tokenCounts = validChunkTokenCounts(validMelFrames, chunkCount);
        EncoderContext context = new EncoderContext(
                chunkCount, validMelFrames, boundaries, tokenCounts);

        try (Tensor melChunks = buildMelChunks(logMel, paddedFrames, chunkCount)) {
            Tensor encoded = pipeline.compute(melChunks, context);
            if (encoded.shape().rank() != 2
                    || encoded.shape().dim(0) != boundaries[boundaries.length - 1]
                    || encoded.shape().dim(1) != config.outputDimension()) {
                encoded.release();
                throw new IllegalStateException("Qwen3-ASR audio encoder pipeline returned an invalid tensor shape");
            }
            return new EncoderOutput(encoded, boundaries, tokenCounts);
        }
    }

    private AudioEncoderPipeline<EncoderContext> createPipeline() {
        List<AudioEncoderStage<EncoderContext>> stages = new ArrayList<>(layers.size() + 4);
        stages.add(new AudioEncoderStage<>() {
            @Override public String name() { return "convolutional-subsampler"; }
            @Override public Tensor compute(Tensor input, EncoderContext context) {
                return subsampler.compute(input);
            }
            @Override public void close() { subsampler.close(); }
        });
        stages.add(new AudioEncoderStage<>() {
            @Override public String name() { return "chunk-position-encoding"; }
            @Override public Tensor compute(Tensor input, EncoderContext context) {
                return addChunkPositions(input, context.chunkCount());
            }
        });
        stages.add(new AudioEncoderStage<>() {
            @Override public String name() { return "valid-token-packing"; }
            @Override public Tensor compute(Tensor input, EncoderContext context) {
                return packValidTokens(input, context.validMelFrames(), context.chunkCount());
            }
        });
        for (int index = 0; index < layers.size(); index++) {
            Qwen3AsrTensorAudioEncoderLayer layer = layers.get(index);
            String name = "transformer-layer-" + index;
            stages.add(new AudioEncoderStage<>() {
                @Override public String name() { return name; }
                @Override public Tensor compute(Tensor input, EncoderContext context) {
                    return layer.compute(input, context.cumulativeSequenceLengths());
                }
                @Override public void close() { layer.close(); }
            });
        }
        stages.add(new AudioEncoderStage<>() {
            @Override public String name() { return "output-projection"; }
            @Override public Tensor compute(Tensor input, EncoderContext context) {
                return outputHead.compute(input);
            }
            @Override public void close() { outputHead.close(); }
        });
        return new AudioEncoderPipeline<>(stages);
    }

    private Tensor buildMelChunks(float[][] logMel, int paddedFrames, int chunkCount) {
        int chunkElements = Math.multiplyExact(config.numMelBins(), melFramesPerChunk);
        float[] values = new float[Math.multiplyExact(chunkCount, chunkElements)];
        for (int chunk = 0; chunk < chunkCount; chunk++) {
            int sourceStart = chunk * melFramesPerChunk;
            int available = Math.max(0, Math.min(melFramesPerChunk, paddedFrames - sourceStart));
            for (int mel = 0; mel < config.numMelBins(); mel++) {
                if (available > 0) {
                    int destination = chunk * chunkElements + mel * melFramesPerChunk;
                    System.arraycopy(logMel[mel], sourceStart, values, destination, available);
                }
            }
        }
        return TensorFactory.of(values, backend, chunkCount, 1, config.numMelBins(), melFramesPerChunk);
    }

    private Tensor addChunkPositions(Tensor subsampled, int chunkCount) {
        float[] values = new float[Math.multiplyExact(
                Math.multiplyExact(chunkCount, encodedFramesPerChunk), config.modelDimension())];
        for (int chunk = 0; chunk < chunkCount; chunk++) {
            System.arraycopy(positionTable, 0, values,
                    chunk * positionTable.length, positionTable.length);
        }
        try (Tensor positions = TensorFactory.of(values, backend,
                chunkCount, encodedFramesPerChunk, config.modelDimension())) {
            return subsampled.add(positions);
        }
    }

    private Tensor packValidTokens(Tensor positioned, int validMelFrames, int chunkCount) {
        long totalTokens = 0;
        int[] tokenCounts = validChunkTokenCounts(validMelFrames, chunkCount);
        for (int count : tokenCounts) totalTokens = Math.addExact(totalTokens, count);
        Tensor assembled = TensorFactory.zeros(backend, totalTokens, config.modelDimension());
        int destinationStart = 0;
        try {
            for (int chunk = 0; chunk < chunkCount; chunk++) {
                int count = tokenCounts[chunk];
                int[] indices = new int[count];
                for (int i = 0; i < count; i++) indices[i] = destinationStart + i;
                try (Tensor chunkSlice = positioned.slice(
                             new long[]{chunk, 0, 0},
                             new long[]{1, count, config.modelDimension()});
                     Tensor rows = chunkSlice.reshape(count, config.modelDimension());
                     Tensor indexTensor = TensorFactory.of(indices, backend, count)) {
                    Tensor next = assembled.indexAdd(0, indexTensor, rows);
                    assembled.release();
                    assembled = next;
                }
                destinationStart += count;
            }
            return assembled;
        } catch (RuntimeException | Error failure) {
            assembled.release();
            throw failure;
        }
    }

    private int[] attentionBoundaries(int validMelFrames, int chunkCount) {
        int[] counts = validChunkTokenCounts(validMelFrames, chunkCount);
        List<Integer> boundaries = new ArrayList<>();
        boundaries.add(0);
        int tokens = 0;
        for (int chunk = 0; chunk < chunkCount; chunk++) {
            tokens = Math.addExact(tokens, counts[chunk]);
            if ((chunk + 1) % chunksPerAttentionWindow == 0 || chunk == chunkCount - 1) {
                boundaries.add(tokens);
            }
        }
        return boundaries.stream().mapToInt(Integer::intValue).toArray();
    }

    private int[] validChunkTokenCounts(int validMelFrames, int chunkCount) {
        int[] counts = new int[chunkCount];
        for (int chunk = 0; chunk < chunkCount; chunk++) {
            int chunkStart = chunk * melFramesPerChunk;
            int validFrames = Math.min(melFramesPerChunk, validMelFrames - chunkStart);
            counts[chunk] = Qwen3AsrEncoderPlan.convolutionOutputLength(validFrames);
        }
        return counts;
    }

    private int validateInput(float[][] input, int validFrames) {
        if (input == null || input.length != config.numMelBins()
                || input[0] == null || input[0].length == 0) {
            throw new IllegalArgumentException("logMel must have shape [numMelBins, paddedFrames]");
        }
        int paddedFrames = input[0].length;
        if (validFrames <= 0 || validFrames > paddedFrames) {
            throw new IllegalArgumentException("validMelFrames must be in (0, paddedFrames]");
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
        return paddedFrames;
    }

    private static int ceilDiv(int value, int divisor) {
        return 1 + (value - 1) / divisor;
    }

    @Override
    public void close() {
        pipeline.close();
    }

    private record EncoderContext(
            int chunkCount,
            int validMelFrames,
            int[] cumulativeSequenceLengths,
            int[] validChunkTokenCounts) {
        private EncoderContext {
            cumulativeSequenceLengths = cumulativeSequenceLengths.clone();
            validChunkTokenCounts = validChunkTokenCounts.clone();
        }
        @Override public int[] cumulativeSequenceLengths() {
            return cumulativeSequenceLengths.clone();
        }
        @Override public int[] validChunkTokenCounts() {
            return validChunkTokenCounts.clone();
        }
    }

    /** Output tensor ownership belongs to the caller; metadata arrays are defensive copies. */
    public record EncoderOutput(
            Tensor hiddenStates,
            int[] cumulativeSequenceLengths,
            int[] validChunkTokenCounts) implements AutoCloseable {
        public EncoderOutput {
            Objects.requireNonNull(hiddenStates, "hiddenStates");
            cumulativeSequenceLengths = cumulativeSequenceLengths.clone();
            validChunkTokenCounts = validChunkTokenCounts.clone();
        }
        @Override public int[] cumulativeSequenceLengths() { return cumulativeSequenceLengths.clone(); }
        @Override public int[] validChunkTokenCounts() { return validChunkTokenCounts.clone(); }
        @Override public void close() { hiddenStates.release(); }
    }
}
