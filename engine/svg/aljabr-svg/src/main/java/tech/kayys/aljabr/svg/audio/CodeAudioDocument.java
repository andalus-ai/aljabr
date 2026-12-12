package tech.kayys.aljabr.svg.audio;

import java.util.List;

/** Parsed, immutable CodeAudio metadata and sparse frame coefficients. */
public record CodeAudioDocument(
        int sampleRate,
        int sampleCount,
        String profile,
        int transformSize,
        List<Frame> frames,
        List<Band> bands) {

    public CodeAudioDocument {
        if (sampleRate <= 0 || sampleCount < 0 || transformSize <= 0) {
            throw new IllegalArgumentException("Invalid CodeAudio stream dimensions");
        }
        frames = List.copyOf(frames);
        bands = List.copyOf(bands);
    }

    public int hopSize() {
        return transformSize;
    }

    public int windowSize() {
        return Math.multiplyExact(transformSize, 2);
    }

    public double durationSeconds() {
        return (double) sampleCount / sampleRate;
    }

    public record CoefficientRun(int firstBin, List<Integer> quantizedCoefficients) {
        public CoefficientRun {
            if (firstBin < 0 || quantizedCoefficients.isEmpty() || quantizedCoefficients.size() > 16) {
                throw new IllegalArgumentException("Invalid CodeAudio coefficient run");
            }
            quantizedCoefficients = List.copyOf(quantizedCoefficients);
        }
    }

    public record Frame(double timeSeconds, double gainOffsetDb, double groupGainDb,
                        List<CoefficientRun> runs) {
        public Frame {
            if (!Double.isFinite(timeSeconds) || timeSeconds < 0
                    || !Double.isFinite(gainOffsetDb) || !Double.isFinite(groupGainDb)) {
                throw new IllegalArgumentException("Invalid CodeAudio frame metadata");
            }
            runs = List.copyOf(runs);
        }

        public double gainDb() {
            return groupGainDb + gainOffsetDb;
        }
    }

    /** Band envelope knots are retained as documented time/dB pairs. */
    public record Band(int lowBin, int highBin, List<EnvelopeKnot> knots) {
        public Band {
            if (lowBin < 0 || highBin < lowBin) {
                throw new IllegalArgumentException("Invalid CodeAudio band range");
            }
            knots = List.copyOf(knots);
        }
    }

    public record EnvelopeKnot(double timeSeconds, double levelDb) {
        public EnvelopeKnot {
            if (!Double.isFinite(timeSeconds) || timeSeconds < 0 || !Double.isFinite(levelDb)) {
                throw new IllegalArgumentException("Invalid CodeAudio envelope knot");
            }
        }
    }
}
