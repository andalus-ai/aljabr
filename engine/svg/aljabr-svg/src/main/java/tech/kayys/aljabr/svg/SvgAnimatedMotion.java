package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

/**
 * Typed, non-evaluating metadata for an SVG {@code animateMotion} declaration.
 *
 * <p>The path is retained as source text; it is not parsed, sampled or applied.
 * Key-point and key-time tokens are likewise retained without timeline
 * evaluation. The owning {@link SvgAnimation} preserves every raw attribute.</p>
 */
public record SvgAnimatedMotion(
        Optional<String> path,
        String sourceRotate,
        Rotate rotate,
        List<String> keyPoints,
        List<String> keyTimes,
        Optional<String> origin) {

    public SvgAnimatedMotion {
        path = path == null ? Optional.empty() : path;
        if (sourceRotate == null || rotate == null) {
            throw new IllegalArgumentException("rotate metadata must not be null");
        }
        keyPoints = List.copyOf(keyPoints);
        keyTimes = List.copyOf(keyTimes);
        origin = origin == null ? Optional.empty() : origin;
    }

    static SvgAnimatedMotion parse(java.util.Map<String, String> attributes) {
        String path = attributes.get("path");
        String sourceRotate = attributes.getOrDefault("rotate", "0");
        return new SvgAnimatedMotion(
                Optional.ofNullable(path),
                sourceRotate,
                Rotate.parse(sourceRotate),
                tokens(attributes.get("keyPoints")),
                tokens(attributes.get("keyTimes")),
                Optional.ofNullable(attributes.get("origin")));
    }

    private static List<String> tokens(String source) {
        if (source == null || source.isBlank()) return List.of();
        return Arrays.stream(source.split(";", -1)).map(String::trim).toList();
    }

    /** Rotation policy or numeric angle; unresolved source is preserved. */
    public record Rotate(Kind kind, Optional<BigDecimal> angle, String source) {
        public Rotate {
            if (kind == null || source == null) {
                throw new IllegalArgumentException("rotate fields must not be null");
            }
            angle = angle == null ? Optional.empty() : angle;
        }

        static Rotate parse(String source) {
            String value = source.trim();
            if ("auto".equals(value)) return new Rotate(Kind.AUTO, Optional.empty(), source);
            if ("auto-reverse".equals(value)) {
                return new Rotate(Kind.AUTO_REVERSE, Optional.empty(), source);
            }
            try {
                return new Rotate(Kind.ANGLE, Optional.of(new BigDecimal(value)), source);
            } catch (NumberFormatException ignored) {
                return new Rotate(Kind.UNRESOLVED, Optional.empty(), source);
            }
        }

        public enum Kind { AUTO, AUTO_REVERSE, ANGLE, UNRESOLVED }
    }
}
