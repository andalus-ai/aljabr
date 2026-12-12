package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import org.junit.jupiter.api.Test;

class SvgInspectorTest {
    private final SvgInspector inspector = new SvgInspector();

    @Test
    void inspectsQwenStyleStructuredSvgWithoutExecutingIt() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480">
                  <defs><linearGradient id="g"><stop offset="0"/></linearGradient></defs>
                  <g><path d="M0 0 L10 10"/><text>hello</text></g>
                  <animateTransform attributeName="transform"/>
                  <cosine at="0s" bins="1:2"/><band index="0"/>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        assertEquals(1, result.pathCount());
        assertEquals(1, result.textElementCount());
        assertEquals(1, result.gradientCount());
        assertEquals(1, result.animationElementCount());
        assertEquals(1, result.cosineFrameCount());
        assertEquals(1, result.bandCount());
        assertEquals("640", result.width());
        assertTrue(result.isSafeForRestrictedRendering());
    }

    @Test
    void reportsActiveContentAndExternalReferences() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <script>alert(1)</script>
                  <image href="https://example.invalid/image.png"/>
                  <rect onload="alert(1)"/>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        assertFalse(result.isSafeForRestrictedRendering());
        assertEquals(3, result.securityFindings().size());
    }

    @Test
    void rejectsDtdAndExternalEntityPayloads() {
        String svg = """
                <!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]>
                <svg xmlns="http://www.w3.org/2000/svg">&x;</svg>
                """;
        try {
            SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
            assertFalse(result.isSafeForRestrictedRendering());
        } catch (SvgInspectionException expected) {
            // A parser may reject the DTD outright; neither path resolves the entity.
        }
    }

    @Test
    void blocksExternalCssAndStylesheetProcessingInstructions() {
        String svg = """
                <?xml-stylesheet href="https://example.invalid/style.css"?>
                <svg xmlns="http://www.w3.org/2000/svg">
                  <style>.x { fill: url(https://example.invalid/p.svg#paint); }</style>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        assertFalse(result.isSafeForRestrictedRendering());
        assertEquals(2, result.securityFindings().size());
    }

    @Test
    void rejectsNonSvgRoot() {
        assertThrows(SvgInspectionException.class,
                () -> inspector.inspect("<html/>".getBytes(StandardCharsets.UTF_8)));
    }

    @Test
    void strictValidationRejectsUnsafeContent() {
        byte[] svg = "<svg><script/></svg>".getBytes(StandardCharsets.UTF_8);
        assertThrows(SvgInspectionException.class, () -> inspector.validateSafe(svg));
    }

    @Test
    void enforcesInputAndNestingLimits() {
        SvgInspector small = new SvgInspector(new SvgInspector.Limits(32, 2, 10, 4, 16));
        assertThrows(SvgInspectionException.class,
                () -> small.inspect(("<svg>" + " ".repeat(40) + "</svg>").getBytes(StandardCharsets.UTF_8)));
    }
}
