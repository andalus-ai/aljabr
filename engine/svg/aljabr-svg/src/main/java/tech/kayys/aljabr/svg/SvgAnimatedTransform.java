package tech.kayys.aljabr.svg;

import java.util.List;
import java.util.Optional;

/**
 * Typed, non-evaluating metadata for an SVG {@code animateTransform} element.
 *
 * <p>Each value is interpreted only as the argument list for its declared
 * transform type. Original attribute strings remain available on the owning
 * {@link SvgAnimation}; this record does not interpolate or apply transforms.</p>
 */
public record SvgAnimatedTransform(
        String sourceType,
        Type type,
        Optional<SvgTransform> from,
        Optional<SvgTransform> to,
        Optional<SvgTransform> by,
        List<SvgTransform> values) {

    public SvgAnimatedTransform {
        if (sourceType == null || type == null) {
            throw new IllegalArgumentException("transform type metadata must not be null");
        }
        from = from == null ? Optional.empty() : from;
        to = to == null ? Optional.empty() : to;
        by = by == null ? Optional.empty() : by;
        values = List.copyOf(values);
    }

    static SvgAnimatedTransform parse(java.util.Map<String, String> attributes) {
        String sourceType = attributes.get("type");
        if (sourceType == null) sourceType = "";
        Type type = Type.from(sourceType);
        return new SvgAnimatedTransform(
                sourceType,
                type,
                parseOptional(sourceType, attributes.get("from")),
                parseOptional(sourceType, attributes.get("to")),
                parseOptional(sourceType, attributes.get("by")),
                parseValues(sourceType, attributes.get("values")));
    }

    private static Optional<SvgTransform> parseOptional(String type, String value) {
        return value == null ? Optional.empty() : Optional.of(parseValue(type, value));
    }

    private static List<SvgTransform> parseValues(String type, String source) {
        if (source == null) return List.of();
        return java.util.Arrays.stream(source.split(";", -1))
                .map(String::trim)
                .map(value -> parseValue(type, value))
                .toList();
    }

    private static SvgTransform parseValue(String type, String value) {
        String function = switch (Type.from(type)) {
            case MATRIX -> "matrix";
            case TRANSLATE -> "translate";
            case SCALE -> "scale";
            case ROTATE -> "rotate";
            case SKEW_X -> "skewX";
            case SKEW_Y -> "skewY";
            case UNKNOWN -> type;
        };
        List<SvgTransform> parsed = SvgTransformList.parse(function + "(" + value + ")");
        return parsed.isEmpty()
                ? new SvgTransform(SvgTransform.Kind.UNRESOLVED, function, value, List.of())
                : parsed.getFirst();
    }

    public enum Type {
        MATRIX, TRANSLATE, SCALE, ROTATE, SKEW_X, SKEW_Y, UNKNOWN;

        static Type from(String value) {
            return switch (value) {
                case "matrix" -> MATRIX;
                case "translate" -> TRANSLATE;
                case "scale" -> SCALE;
                case "rotate" -> ROTATE;
                case "skewX" -> SKEW_X;
                case "skewY" -> SKEW_Y;
                default -> UNKNOWN;
            };
        }
    }
}
