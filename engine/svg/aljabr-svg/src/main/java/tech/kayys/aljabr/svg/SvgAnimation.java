package tech.kayys.aljabr.svg;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Immutable, non-executable description of an SVG animation declaration.
 *
 * <p>Values remain in their source syntax. Typed timing accessors parse only
 * standalone SVG/SMIL time tokens; event/syncbase expressions remain
 * unresolved. This type does not evaluate timing, CSS, keyframes, scripts,
 * or transforms.</p>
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

    /**
     * Returns parsed begin-list tokens for SVG animation elements.
     * The raw attribute remains available through {@link #attributes()}.
     */
    public List<SvgTimeValue> beginTimes() {
        return svgTimeList("begin");
    }

    /**
     * Returns parsed end-list tokens for SVG animation elements.
     * The raw attribute remains available through {@link #attributes()}.
     */
    public List<SvgTimeValue> endTimes() {
        return svgTimeList("end");
    }

    /** Returns the parsed SVG duration token, if a dur attribute is present. */
    public Optional<SvgTimeValue> duration() {
        return svgTimeAttribute("dur");
    }

    /**
     * Returns typed argument metadata for an SVG {@code animateTransform} element.
     * The raw {@code type}, {@code from}, {@code to}, {@code by}, and
     * {@code values} attributes remain available through {@link #attributes()}.
     * No interpolation or transform application is performed.
     */
    public Optional<SvgAnimatedTransform> animatedTransform() {
        if (kind != Kind.SVG_ANIMATION_ELEMENT
                || !"animateTransform".equalsIgnoreCase(elementName)) {
            return Optional.empty();
        }
        return Optional.of(SvgAnimatedTransform.parse(attributes));
    }

    /**
     * Returns typed, non-evaluating metadata for an SVG {@code animateMotion} element.
     * Path, keyPoints and keyTimes remain source declarations; no motion path
     * parsing, sampling, interpolation or target transformation is performed.
     */
    public Optional<SvgAnimatedMotion> animatedMotion() {
        if (kind != Kind.SVG_ANIMATION_ELEMENT
                || !"animateMotion".equalsIgnoreCase(elementName)) {
            return Optional.empty();
        }
        return Optional.of(SvgAnimatedMotion.parse(attributes));
    }

    /** Returns the parsed repeat count; unsupported values remain unresolved. */
    public Optional<SvgRepeatCount> repeatCount() {
        if (kind != Kind.SVG_ANIMATION_ELEMENT) return Optional.empty();
        String value = attributes.get("repeatCount");
        return value == null ? Optional.empty() : Optional.of(SvgRepeatCount.parse(value));
    }

    /** Returns the parsed repeat duration; unsupported values remain unresolved. */
    public Optional<SvgTimeValue> repeatDuration() {
        return svgTimeAttribute("repeatDur");
    }

    private Optional<SvgTimeValue> svgTimeAttribute(String attributeName) {
        if (kind != Kind.SVG_ANIMATION_ELEMENT) return Optional.empty();
        String value = attributes.get(attributeName);
        return value == null ? Optional.empty() : Optional.of(SvgTimeValue.parseSvg(value));
    }

    private List<SvgTimeValue> svgTimeList(String attributeName) {
        if (kind != Kind.SVG_ANIMATION_ELEMENT) return List.of();
        String value = attributes.get(attributeName);
        if (value == null || value.isBlank()) return List.of();
        return Arrays.stream(value.split(";", -1))
                .map(String::trim)
                .map(SvgTimeValue::parseSvg)
                .toList();
    }

    /**
     * Returns parsed keyframe rules for an embedded CSS stylesheet declaration.
     * CSS declarations on individual elements and SVG/SMIL animation elements
     * do not expose stylesheet keyframes through this accessor.
     */
    public List<SvgCssKeyframes> keyframes() {
        if (kind != Kind.CSS_KEYFRAMES_STYLESHEET || declaration == null) return List.of();
        return SvgCssKeyframes.parse(declaration);
    }

    /**
     * Returns typed CSS animation longhands for an inline style declaration.
     * CSS shorthand declarations and stylesheet cascade are intentionally not evaluated.
     */
    public Optional<SvgCssAnimation> cssAnimation() {
        if (kind != Kind.INLINE_CSS_ANIMATION || declaration == null) return Optional.empty();
        return Optional.of(SvgCssAnimation.parse(declaration));
    }

    public enum Kind {
        SVG_ANIMATION_ELEMENT,
        INLINE_CSS_ANIMATION,
        CSS_KEYFRAMES_STYLESHEET
    }
}
