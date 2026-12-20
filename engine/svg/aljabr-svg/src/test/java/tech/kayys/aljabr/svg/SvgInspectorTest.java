package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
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
    void exposesSvgAnimationTimelineDeclarationsAsImmutableData() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <rect id="box">
                    <animateTransform attributeName="transform" type="translate"
                        from="0 0" to="100 0" begin="1s" dur="2s" repeatCount="indefinite"/>
                  </rect>
                  <style>@keyframes pulse { from { opacity: 0; } to { opacity: 1; } }
                    .pulse { animation: pulse 2s ease-in-out infinite; }</style>
                  <circle id="dot" style="animation-name: pulse; animation-duration: 2s"/>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));

        assertEquals(1, result.animationElementCount());
        assertEquals(3, result.animations().size());
        SvgAnimation svgAnimation = result.animations().get(0);
        assertEquals(SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, svgAnimation.kind());
        assertEquals("box", svgAnimation.targetElementId());
        assertEquals("1s", svgAnimation.attributes().get("begin"));
        var animatedTransform = svgAnimation.animatedTransform().orElseThrow();
        assertEquals(SvgAnimatedTransform.Type.TRANSLATE, animatedTransform.type());
        assertEquals(new java.math.BigDecimal("0"),
                animatedTransform.from().orElseThrow().arguments().getFirst());
        assertEquals(new java.math.BigDecimal("100"),
                animatedTransform.to().orElseThrow().arguments().getFirst());
        assertTrue(animatedTransform.by().isEmpty());
        assertEquals("0 0", svgAnimation.attributes().get("from"));
        assertEquals(SvgAnimation.Kind.CSS_KEYFRAMES_STYLESHEET, result.animations().get(1).kind());
        assertTrue(result.animations().get(1).declaration().contains("@keyframes pulse"));
        assertEquals(SvgAnimation.Kind.INLINE_CSS_ANIMATION, result.animations().get(2).kind());
        assertEquals("dot", result.animations().get(2).targetElementId());
        assertTrue(result.isSafeForRestrictedRendering());
    }


    @Test
    void exposesTypedAnimateTransformValuesWithoutEvaluatingTimeline() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <rect id="shape">
                    <animateTransform attributeName="transform" type="rotate"
                        from="0 10 20" to="90 10 20" by="5"
                        values="0 10 20;45 10 20;90 10 20" dur="2s"/>
                  </rect>
                  <animate attributeName="opacity" from="0" to="1"/>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        SvgAnimation rotate = result.animations().getFirst();
        var metadata = rotate.animatedTransform().orElseThrow();

        assertEquals(SvgAnimatedTransform.Type.ROTATE, metadata.type());
        assertEquals(3, metadata.from().orElseThrow().arguments().size());
        assertEquals(new BigDecimal("90"), metadata.to().orElseThrow().arguments().getFirst());
        assertEquals(new BigDecimal("5"), metadata.by().orElseThrow().arguments().getFirst());
        assertEquals(3, metadata.values().size());
        assertEquals("90 10 20", rotate.attributes().get("to"));
        assertTrue(result.animations().get(1).animatedTransform().isEmpty());
    }

    @Test
    void preservesUnsupportedAnimateTransformTypeAndMalformedValues() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <g><animateTransform type="matrix" from="1 2" to="1 0 0 1 0 0"/></g>
                  <g><animateTransform type="futureTransform" from="1 2"/></g>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        var malformed = result.animations().getFirst().animatedTransform().orElseThrow();
        assertFalse(malformed.from().orElseThrow().isResolved());
        assertTrue(malformed.to().orElseThrow().isResolved());

        var unknown = result.animations().get(1).animatedTransform().orElseThrow();
        assertEquals(SvgAnimatedTransform.Type.UNKNOWN, unknown.type());
        assertFalse(unknown.from().orElseThrow().isResolved());
        assertEquals("1 2", result.animations().get(1).attributes().get("from"));
    }

    @Test
    void exposesTypedAnimateMotionDeclarationsWithoutEvaluatingMotion() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <path id="route" d="M0 0 L100 100"/>
                  <g id="vehicle">
                    <animateMotion path="M0 0 C10 20 80 20 100 0"
                        rotate="auto-reverse" keyPoints="0;0.5;1"
                        keyTimes="0;0.25;1" origin="0 0" dur="2s"/>
                  </g>
                  <g><animateMotion path="M0 0 L1 1" rotate="45"/></g>
                  <g><animate attributeName="opacity" from="0" to="1"/></g>
                </svg>
                """;
        SvgInspection result = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8));
        var motion = result.animations().getFirst().animatedMotion().orElseThrow();

        assertEquals("M0 0 C10 20 80 20 100 0", motion.path().orElseThrow());
        assertEquals(SvgAnimatedMotion.Rotate.Kind.AUTO_REVERSE, motion.rotate().kind());
        assertEquals(java.util.List.of("0", "0.5", "1"), motion.keyPoints());
        assertEquals(java.util.List.of("0", "0.25", "1"), motion.keyTimes());
        assertEquals("0 0", motion.origin().orElseThrow());
        assertEquals(SvgAnimatedMotion.Rotate.Kind.ANGLE,
                result.animations().get(1).animatedMotion().orElseThrow().rotate().kind());
        assertTrue(result.animations().get(2).animatedMotion().isEmpty());
    }

    @Test
    void preservesUnresolvedAnimateMotionRotateSource() {
        String svg = """
                <svg xmlns="http://www.w3.org/2000/svg">
                  <g><animateMotion rotate="future-mode" path="M0 0 L2 2"/></g>
                </svg>
                """;
        var motion = inspector.inspect(svg.getBytes(StandardCharsets.UTF_8))
                .animations().getFirst().animatedMotion().orElseThrow();
        assertEquals(SvgAnimatedMotion.Rotate.Kind.UNRESOLVED, motion.rotate().kind());
        assertEquals("future-mode", motion.rotate().source());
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
