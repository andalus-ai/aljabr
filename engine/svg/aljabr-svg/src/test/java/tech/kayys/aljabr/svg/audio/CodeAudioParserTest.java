package tech.kayys.aljabr.svg.audio;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.svg.SvgInspectionException;

class CodeAudioParserTest {
    private final CodeAudioParser parser = new CodeAudioParser();

    @Test
    void parsesQ9FramesRunsGroupGainAndBandKnots() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <audio rate="16000" samples="32000" profile="mdct-r16000-h512-q9-legacybg">
                    <g at="0.512s" gainDb="-13">
                      <cosine at="0.960s" gainOffsetDb="0"
                              bins="21:6 44:9 66:6"/>
                      <cosine at="0.992s" gainOffsetDb="-1"
                              bins="14:5,-8,-7 30:-3,-3"/>
                    </g>
                    <band lo="19" hi="32" knots="0s:-45 0.512s:-40 1.0s:-48"/>
                  </audio>
                </svg>
                """;
        CodeAudioDocument result = parser.parse(svg.getBytes(StandardCharsets.UTF_8));
        assertEquals(16000, result.sampleRate());
        assertEquals(32000, result.sampleCount());
        assertEquals(512, result.transformSize());
        assertEquals(1024, result.windowSize());
        assertEquals(2, result.frames().size());
        assertEquals(-13.0, result.frames().get(0).gainDb());
        assertEquals(-14.0, result.frames().get(1).gainDb());
        assertEquals(2, result.frames().get(1).runs().get(0).quantizedCoefficients().size());
        assertEquals(1, result.bands().size());
        assertEquals(3, result.bands().get(0).knots().size());
    }

    @Test
    void parsesDocumentedAudioWithoutNoiseBands() {
        String svg = """
                <svg><audio rate="16000" samples="70400" profile="mdct-r16000-h512-q9">
                  <g gainDb="-21"><cosine at="2.048s" gainOffsetDb="-1" bins="75:-2,0,4,-4,2,9,7,4,-3 162:-2,2"/></g>
                </audio></svg>
                """;
        CodeAudioDocument result = parser.parse(svg.getBytes(StandardCharsets.UTF_8));
        assertEquals(-22.0, result.frames().get(0).gainDb());
        assertTrue(result.bands().isEmpty());
    }

    @Test
    void rejectsInvalidQ9CoefficientAndMalformedRuns() {
        String invalid = """
                <svg><audio rate="16000" samples="100" profile="mdct-r16000-h512-q9">
                  <cosine at="0s" bins="4:10"/>
                </audio></svg>
                """;
        assertThrows(SvgInspectionException.class,
                () -> parser.parse(invalid.getBytes(StandardCharsets.UTF_8)));
    }

    @Test
    void rejectsMissingProfileWindowSize() {
        String invalid = "<svg><audio rate=\"16000\" samples=\"10\" profile=\"unknown\"/></svg>";
        assertThrows(SvgInspectionException.class,
                () -> parser.parse(invalid.getBytes(StandardCharsets.UTF_8)));
    }
}
