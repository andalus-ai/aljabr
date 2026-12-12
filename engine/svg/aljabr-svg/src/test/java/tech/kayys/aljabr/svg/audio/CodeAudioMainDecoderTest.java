package tech.kayys.aljabr.svg.audio;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import org.junit.jupiter.api.Test;

class CodeAudioMainDecoderTest {
    private final CodeAudioParser parser = new CodeAudioParser();
    private final CodeAudioMainDecoder decoder = new CodeAudioMainDecoder();

    @Test
    void synthesizesTheDocumentedWindowedCosineBasis() {
        String svg = """
                <svg><audio rate="8" samples="8" profile="mdct-r8-h2-q9">
                  <cosine at="0s" gainOffsetDb="0" bins="0:9"/>
                </audio></svg>
                """;
        double[] pcm = decoder.decodeMainComponent(parser.parse(svg.getBytes(StandardCharsets.UTF_8)));
        assertEquals(8, pcm.length);
        for (int r = 0; r < 4; r++) {
            double window = Math.sin(Math.PI / 4.0 * (r + 0.5));
            double phase = Math.PI / 2.0 * (r + 0.5 + 1.0) * 0.5;
            assertEquals(window * Math.cos(phase), pcm[r], 1e-12);
        }
        assertEquals(0.0, pcm[4], 0.0);
    }

    @Test
    void appliesGroupAndFrameGainInDecibels() {
        String svg = """
                <svg><audio rate="8" samples="8" profile="mdct-r8-h2-q9">
                  <g gainDb="-6"><cosine at="0s" gainOffsetDb="6" bins="0:9"/></g>
                </audio></svg>
                """;
        double[] pcm = decoder.decodeMainComponent(parser.parse(svg.getBytes(StandardCharsets.UTF_8)));
        double expected = Math.sin(Math.PI / 4.0 * 0.5) * Math.cos(Math.PI / 2.0 * 1.5);
        assertEquals(expected, pcm[0], 1e-12);
    }

    @Test
    void refusesToSilentlyDropBackgroundBands() {
        String svg = """
                <svg><audio rate="8" samples="8" profile="mdct-r8-h2-q9">
                  <cosine at="0s" bins="0:9"/>
                  <band lo="0" hi="1" knots="0s:-40"/>
                </audio></svg>
                """;
        CodeAudioDocument document = parser.parse(svg.getBytes(StandardCharsets.UTF_8));
        assertThrows(UnsupportedOperationException.class, () -> decoder.decodeMainComponent(document));
    }
}
