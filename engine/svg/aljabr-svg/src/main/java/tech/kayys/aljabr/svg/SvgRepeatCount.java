package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.Objects;
import java.util.regex.Pattern;

/**
 * A parsed SVG animation repeat-count token.
 *
 * <p>This value describes syntax only; it does not expand repeats or evaluate
 * animation timing. Unsupported or invalid values retain their source text.</p>
 */
public record SvgRepeatCount(Kind kind, String source, BigDecimal count) {

    private static final Pattern NUMBER = Pattern.compile(
            "[+]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?");

    public SvgRepeatCount {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(source, "source");
        if ((kind == Kind.NUMERIC) != (count != null)) {
            throw new IllegalArgumentException("count must be present only for numeric repeat counts");
        }
        if (count != null && count.signum() < 0) {
            throw new IllegalArgumentException("repeat count must not be negative");
        }
    }

    /** Parses a non-negative numeric count or {@code indefinite}. */
    public static SvgRepeatCount parse(String source) {
        Objects.requireNonNull(source, "source");
        String value = source.trim();
        if (value.equals("indefinite")) {
            return new SvgRepeatCount(Kind.INDEFINITE, source, null);
        }
        if (NUMBER.matcher(value).matches()) {
            return new SvgRepeatCount(Kind.NUMERIC, source, new BigDecimal(value));
        }
        return new SvgRepeatCount(Kind.UNRESOLVED, source, null);
    }

    public enum Kind {
        NUMERIC,
        INDEFINITE,
        UNRESOLVED
    }
}
