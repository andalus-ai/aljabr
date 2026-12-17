package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SvgCssAnimationTest {

    @Test
    void parsesSupportedAnimationLonghandsWithoutEvaluatingThem() {
        SvgCssAnimation css = SvgCssAnimation.parse("""
                animation-name: pulse, fade;
                animation-duration: 2s, 250ms;
                animation-delay: -100ms, 0s;
                animation-iteration-count: 2.5, infinite;
                animation-direction: alternate, reverse;
                animation-fill-mode: both, forwards;
                animation-timing-function: cubic-bezier(0.1, 0.2, 0.3, 0.4), steps(4, end)
                """);

        assertEquals(java.util.List.of("pulse", "fade"), css.names());
        assertEquals(new BigDecimal("2"), css.durations().get(0).seconds());
        assertEquals(new BigDecimal("0.250"), css.durations().get(1).seconds());
        assertEquals(new BigDecimal("-0.100"), css.delays().get(0).seconds());
        assertEquals(new BigDecimal("2.5"), css.iterationCounts().get(0).count());
        assertEquals(SvgCssAnimation.IterationCount.Kind.INFINITE, css.iterationCounts().get(1).kind());
        assertEquals(SvgCssAnimation.Keyword.Kind.SUPPORTED, css.directions().get(0).kind());
        assertEquals(SvgCssAnimation.Keyword.Kind.SUPPORTED, css.fillModes().get(0).kind());
        assertEquals(2, css.timingFunctions().size());
        assertEquals("cubic-bezier(0.1, 0.2, 0.3, 0.4)", css.timingFunctions().get(0));
    }

    @Test
    void preservesUnsupportedLonghandValuesAsUnresolved() {
        SvgCssAnimation css = SvgCssAnimation.parse(
                "animation-duration: calc(1s + 2ms); animation-iteration-count: var(--count);"
                        + " animation-direction: sideways; animation-fill-mode: none");
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, css.durations().get(0).kind());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION,
                SvgCssAnimation.parse("animation-duration: -1s").durations().getFirst().kind());
        assertEquals(SvgCssAnimation.IterationCount.Kind.UNRESOLVED, css.iterationCounts().get(0).kind());
        assertEquals(SvgCssAnimation.Keyword.Kind.UNRESOLVED, css.directions().get(0).kind());
        assertEquals("calc(1s + 2ms)", css.declarations().get("animation-duration"));
    }

    @Test
    void exposesInlineCssAnimationThroughSvgAnimation() {
        SvgAnimation animation = new SvgAnimation(
                SvgAnimation.Kind.INLINE_CSS_ANIMATION, "rect", "shape",
                Map.of("style", "animation-name: pulse; animation-duration: 1s"),
                "animation-name: pulse; animation-duration: 1s");
        assertEquals("pulse", animation.cssAnimation().orElseThrow().names().getFirst());
        assertEquals(new BigDecimal("1"), animation.cssAnimation().orElseThrow().durations().getFirst().seconds());
    }

    @Test
    void doesNotInterpretCssStylesheetOrSvgSmilAsInlineLonghands() {
        SvgAnimation stylesheet = new SvgAnimation(
                SvgAnimation.Kind.CSS_KEYFRAMES_STYLESHEET, "style", null, Map.of(), "@keyframes pulse {}");
        SvgAnimation smil = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, "animate", null, Map.of("dur", "1s"), null);
        assertTrue(stylesheet.cssAnimation().isEmpty());
        assertTrue(smil.cssAnimation().isEmpty());
    }
}
