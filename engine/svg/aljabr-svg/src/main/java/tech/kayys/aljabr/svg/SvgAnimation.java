package tech.kayys.aljabr.svg;

import java.util.Map;

/**
 * Immutable, non-executable description of an SVG animation declaration.
 *
 * <p>Values remain in their source syntax. This type does not evaluate timing,
 * CSS, keyframes, scripts, or transforms.</p>
 */
public record SvgAnimation(
        Kind kind,
        String elementName,
        String targetElementId,
        Map<String, String> attributes,
        String declaration) {

    public SvgAnimation {
        if (kind == null) throw new IllegalArgumentException("kind must not be null");
        attributes = Map.copyOf(attributes);
    }

    public enum Kind {
        SVG_ANIMATION_ELEMENT,
        INLINE_CSS_ANIMATION,
        CSS_KEYFRAMES_STYLESHEET
    }
}
