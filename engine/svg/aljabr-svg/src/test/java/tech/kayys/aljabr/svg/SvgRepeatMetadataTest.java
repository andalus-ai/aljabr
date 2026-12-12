package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SvgRepeatMetadataTest {

    @Test
    void parsesFractionalAndScientificNumericRepeatCounts() {
        assertEquals(new BigDecimal("2.5"), SvgRepeatCount.parse("2.5").count());
        assertEquals(new BigDecimal("0"), SvgRepeatCount.parse("0").count());
        assertEquals(new BigDecimal("1E+3"), SvgRepeatCount.parse("1e3").count());
    }

    @Test
    void distinguishesIndefiniteAndPreservesUnsupportedRepeatCounts() {
        assertEquals(SvgRepeatCount.Kind.INDEFINITE, SvgRepeatCount.parse("indefinite").kind());
        SvgRepeatCount negative = SvgRepeatCount.parse("-1");
        assertEquals(SvgRepeatCount.Kind.UNRESOLVED, negative.kind());
        assertEquals("-1", negative.source());
        assertEquals(SvgRepeatCount.Kind.UNRESOLVED, SvgRepeatCount.parse("2 times").kind());
    }

    @Test
    void exposesRepeatMetadataAndRetainsRawAttributes() {
        SvgAnimation animation = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT,
                "animate",
                "shape",
                Map.of("repeatCount", "2.5", "repeatDur", "1.25s"),
                null);

        assertEquals(new BigDecimal("2.5"), animation.repeatCount().orElseThrow().count());
        assertEquals(new BigDecimal("1.25"), animation.repeatDuration().orElseThrow().seconds());
        assertEquals("2.5", animation.attributes().get("repeatCount"));
        assertEquals("1.25s", animation.attributes().get("repeatDur"));
    }

    @Test
    void parsesIndefiniteRepeatDurationAndKeepsUnsupportedValues() {
        SvgAnimation indefinite = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT,
                "animate",
                null,
                Map.of("repeatCount", "indefinite", "repeatDur", "indefinite"),
                null);
        assertEquals(SvgRepeatCount.Kind.INDEFINITE, indefinite.repeatCount().orElseThrow().kind());
        assertEquals(SvgTimeValue.Kind.INDEFINITE, indefinite.repeatDuration().orElseThrow().kind());

        SvgAnimation unresolved = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT,
                "animate",
                null,
                Map.of("repeatCount", "event-driven", "repeatDur", "media.end"),
                null);
        assertEquals(SvgRepeatCount.Kind.UNRESOLVED, unresolved.repeatCount().orElseThrow().kind());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION,
                unresolved.repeatDuration().orElseThrow().kind());
    }

    @Test
    void cssDeclarationsDoNotExposeSvgRepeatMetadata() {
        SvgAnimation css = new SvgAnimation(
                SvgAnimation.Kind.INLINE_CSS_ANIMATION, null, null, Map.of(), "animation: pulse 2s");
        assertTrue(css.repeatCount().isEmpty());
        assertTrue(css.repeatDuration().isEmpty());
    }

    @Test
    void absentRepeatAttributesRemainAbsent() {
        SvgAnimation animation = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, "animate", null, Map.of(), null);
        assertTrue(animation.repeatCount().isEmpty());
        assertTrue(animation.repeatDuration().isEmpty());
    }
}
