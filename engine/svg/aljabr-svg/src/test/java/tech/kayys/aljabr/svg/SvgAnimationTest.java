package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SvgAnimationTest {

    @Test
    void exposesTypedBeginEndAndDurationWithoutLosingRawAttributes() {
        SvgAnimation animation = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT,
                "animate",
                "shape",
                Map.of("begin", "0s;button.click+250ms;-1s", "end", "5s;indefinite", "dur", "2.5s"),
                null);

        assertEquals(3, animation.beginTimes().size());
        assertEquals(new BigDecimal("0"), animation.beginTimes().get(0).seconds());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, animation.beginTimes().get(1).kind());
        assertEquals(new BigDecimal("-1"), animation.beginTimes().get(2).seconds());
        assertEquals(2, animation.endTimes().size());
        assertEquals(SvgTimeValue.Kind.INDEFINITE, animation.endTimes().get(1).kind());
        assertEquals(new BigDecimal("2.5"), animation.duration().orElseThrow().seconds());
        assertEquals("0s;button.click+250ms;-1s", animation.attributes().get("begin"));
    }

    @Test
    void returnsEmptyTypedTimingForNonSvgDeclarations() {
        SvgAnimation css = new SvgAnimation(
                SvgAnimation.Kind.INLINE_CSS_ANIMATION,
                null,
                "shape",
                Map.of(),
                "animation: pulse 2s");

        assertTrue(css.beginTimes().isEmpty());
        assertTrue(css.endTimes().isEmpty());
        assertTrue(css.duration().isEmpty());
    }

    @Test
    void absentAndBlankTimingAttributesProduceEmptyResults() {
        SvgAnimation animation = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, "animate", null, Map.of("begin", "  "), null);
        assertTrue(animation.beginTimes().isEmpty());
        assertTrue(animation.duration().isEmpty());
    }
}
