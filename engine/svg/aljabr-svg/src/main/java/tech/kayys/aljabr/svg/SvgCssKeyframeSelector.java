package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.Locale;
import java.util.Objects;
import java.util.regex.Pattern;

/**
 * A source-preserving interpretation of one CSS keyframe selector.
 *
 * <p>Selectors outside the supported grammar or percentage range remain
 * unresolved. This type does not interpolate values or evaluate timelines.</p>
 */
public record SvgCssKeyframeSelector(Kind kind, String source, BigDecimal percentage) {

    private static final Pattern PERCENTAGE = Pattern.compile(
            "[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?%");

    public SvgCssKeyframeSelector {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(source, "source");
        if ((kind == Kind.PERCENTAGE) != (percentage != null)) {
            throw new IllegalArgumentException("percentage must be present only for percentage selectors");
        }
        if (percentage != null
                && (percentage.signum() < 0 || percentage.compareTo(BigDecimal.valueOf(100)) > 0)) {
            throw new IllegalArgumentException("keyframe percentage must be between 0 and 100");
        }
    }

    /** Parses {@code from}, {@code to}, or a CSS percentage selector. */
    public static SvgCssKeyframeSelector parse(String source) {
        Objects.requireNonNull(source, "source");
        String value = source.trim();
        String keyword = value.toLowerCase(Locale.ROOT);
        if (keyword.equals("from")) return new SvgCssKeyframeSelector(Kind.FROM, source, null);
        if (keyword.equals("to")) return new SvgCssKeyframeSelector(Kind.TO, source, null);
        if (PERCENTAGE.matcher(value).matches()) {
            BigDecimal percentage = new BigDecimal(value.substring(0, value.length() - 1));
            if (percentage.signum() >= 0 && percentage.compareTo(BigDecimal.valueOf(100)) <= 0) {
                return new SvgCssKeyframeSelector(Kind.PERCENTAGE, source, percentage);
            }
        }
        return new SvgCssKeyframeSelector(Kind.UNRESOLVED, source, null);
    }

    public enum Kind {
        FROM,
        TO,
        PERCENTAGE,
        UNRESOLVED
    }
}
