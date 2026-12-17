package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.List;
import java.util.Objects;

/**
 * Immutable, source-preserving SVG transform function.
 *
 * <p>Arguments are retained as decimal values; this type does not compose,
 * normalize, or apply transforms.</p>
 */
public record SvgTransform(Kind kind, String functionName, String source, List<BigDecimal> arguments) {
    public SvgTransform {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(functionName, "functionName");
        Objects.requireNonNull(source, "source");
        arguments = List.copyOf(arguments);
        if (kind == Kind.UNRESOLVED && !arguments.isEmpty()) {
            throw new IllegalArgumentException("unresolved transforms cannot expose parsed arguments");
        }
    }

    public boolean isResolved() {
        return kind != Kind.UNRESOLVED;
    }

    public enum Kind {
        MATRIX, TRANSLATE, SCALE, ROTATE, SKEW_X, SKEW_Y, UNRESOLVED
    }
}
