package tech.kayys.aljabr.svg.audio;

/**
 * Scalar reference synthesizer for the documented CodeAudio q9 main component.
 *
 * <p>This deliberately does not synthesize the optional band/noise component.
 * Documents containing bands are rejected rather than silently producing
 * incomplete audio. The scalar implementation is the correctness baseline
 * for a later optimized kernel.</p>
 */
public final class CodeAudioMainDecoder {

    /**
     * Synthesizes sparse q9 cosine frames into normalized floating-point PCM.
     *
     * @throws UnsupportedOperationException when background bands are present
     */
    public double[] decodeMainComponent(CodeAudioDocument document) {
        java.util.Objects.requireNonNull(document, "document");
        if (!document.bands().isEmpty()) {
            throw new UnsupportedOperationException(
                    "CodeAudio background-band synthesis is not implemented; refusing partial decode");
        }

        double[] output = new double[document.sampleCount()];
        int n = document.transformSize();
        int windowSize = document.windowSize();
        double rate = document.sampleRate();

        for (CodeAudioDocument.Frame frame : document.frames()) {
            long frameStart = Math.round(frame.timeSeconds() * rate);
            double gain = Math.pow(10.0, frame.gainDb() / 20.0);

            for (CodeAudioDocument.CoefficientRun run : frame.runs()) {
                int bin = run.firstBin();
                for (int q : run.quantizedCoefficients()) {
                    if (q != 0) {
                        double magnitude = Math.pow(Math.abs(q) / 9.0, 2.0);
                        double coefficient = Math.copySign(magnitude * gain, q);
                        double frequencyScale = Math.PI / n * (bin + 0.5);

                        for (int r = 0; r < windowSize; r++) {
                            long sampleIndex = frameStart + r;
                            if (sampleIndex < 0 || sampleIndex >= output.length) continue;

                            double window = Math.sin(Math.PI / (2.0 * n) * (r + 0.5));
                            double phase = (r + 0.5 + n / 2.0) * frequencyScale;
                            output[(int) sampleIndex] += coefficient * window * Math.cos(phase);
                        }
                    }
                    bin++;
                }
            }
        }
        return output;
    }
}
