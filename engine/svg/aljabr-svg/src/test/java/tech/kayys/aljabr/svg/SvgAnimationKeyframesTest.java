package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Map;
import org.junit.jupiter.api.Test;

class SvgAnimationKeyframesTest {

    @Test
    void exposesTypedKeyframesOnlyForStylesheetDeclarations() {
        String css = "@keyframes pulse { from { opacity: 0; } to { opacity: 1; } }";
        SvgAnimation stylesheet = new SvgAnimation(
                SvgAnimation.Kind.CSS_KEYFRAMES_STYLESHEET, "style", null, Map.of(), css);
        assertEquals(1, stylesheet.keyframes().size());
        assertEquals("pulse", stylesheet.keyframes().getFirst().name());

        SvgAnimation inline = new SvgAnimation(
                SvgAnimation.Kind.INLINE_CSS_ANIMATION, "circle", "dot",
                Map.of("style", "animation: pulse 2s"), "animation: pulse 2s");
        assertTrue(inline.keyframes().isEmpty());

        SvgAnimation svg = new SvgAnimation(
                SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, "animate", null, Map.of(), null);
        assertTrue(svg.keyframes().isEmpty());
    }
}
