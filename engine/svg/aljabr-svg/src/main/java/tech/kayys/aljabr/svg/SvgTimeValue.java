package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A parsed, non-evaluating animation time token.
 *
 * <p>SVG/SMIL and CSS use different grammars, so callers must choose the
 * grammar explicitly. Expressions that require event, syncbase, CSS cascade,
 * or runtime evaluation are retained as unsupported source tokens.</p>
 */
public record SvgTimeValue(
        Grammar grammar,
        Kind kind,
        String source,
        BigDecimal seconds) {

    private static final Pattern SVG_UNIT = Pattern.compile("([+-]?)([0-9]+(?:\\.[0-9]+)?)(ms|s)");
    private static final Pattern CSS_UNIT = Pattern.compile("([+-]?)([0-9]+(?:\\.[0-9]+)?)(ms|s)");
    private static final Pattern HMS = Pattern.compile("([0-9]+):([0-5]?[0-9]):([0-5]?[0-9](?:\\.[0-9]+)?)");
    private static final Pattern MS = Pattern.compile("([0-9]+):([0-5]?[0-9](?:\\.[0-9]+)?)");

    public SvgTimeValue {
        Objects.requireNonNull(grammar, "grammar");
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(source, "source");
        if ((kind == Kind.CLOCK_VALUE || kind == Kind.OFFSET) != (seconds != null)) {
            throw new IllegalArgumentException("seconds must be present only for resolved time values");
        }
    }

    /** Parses an SVG/SMIL clock value or offset value; event-based forms remain unresolved. */
    public static SvgTimeValue parseSvg(String source) {
        Objects.requireNonNull(source, "source");
        String value = source.trim();
        if (value.equals("indefinite")) {
            return new SvgTimeValue(Grammar.SVG, Kind.INDEFINITE, source, null);
        }
        Matcher unit = SVG_UNIT.matcher(value);
        if (unit.matches()) {
            BigDecimal amount = new BigDecimal(unit.group(2));
            if (unit.group(3).equals("ms")) amount = amount.movePointLeft(3);
            if (unit.group(1).equals("-")) amount = amount.negate();
            Kind kind = unit.group(1).isEmpty() ? Kind.CLOCK_VALUE : Kind.OFFSET;
            return new SvgTimeValue(Grammar.SVG, kind, source, amount);
        }
        Matcher hms = HMS.matcher(value);
        if (hms.matches()) {
            BigDecimal seconds = new BigDecimal(hms.group(1)).multiply(BigDecimal.valueOf(3600))
                    .add(new BigDecimal(hms.group(2)).multiply(BigDecimal.valueOf(60)))
                    .add(new BigDecimal(hms.group(3)));
            return new SvgTimeValue(Grammar.SVG, Kind.CLOCK_VALUE, source, seconds);
        }
        Matcher ms = MS.matcher(value);
        if (ms.matches()) {
            BigDecimal seconds = new BigDecimal(ms.group(1)).multiply(BigDecimal.valueOf(60))
                    .add(new BigDecimal(ms.group(2)));
            return new SvgTimeValue(Grammar.SVG, Kind.CLOCK_VALUE, source, seconds);
        }
        return new SvgTimeValue(Grammar.SVG, Kind.UNRESOLVED_EXPRESSION, source, null);
    }

    /** Parses a CSS time dimension. Unitless zero is accepted; other unitless values are not. */
    public static SvgTimeValue parseCss(String source) {
        Objects.requireNonNull(source, "source");
        String value = source.trim();
        if (value.equals("0") || value.equals("+0") || value.equals("-0")) {
            return new SvgTimeValue(Grammar.CSS, Kind.CLOCK_VALUE, source, BigDecimal.ZERO);
        }
        Matcher unit = CSS_UNIT.matcher(value);
        if (!unit.matches()) {
            return new SvgTimeValue(Grammar.CSS, Kind.UNRESOLVED_EXPRESSION, source, null);
        }
        BigDecimal seconds = new BigDecimal(unit.group(2));
        if (unit.group(3).equals("ms")) seconds = seconds.movePointLeft(3);
        if (unit.group(1).equals("-")) seconds = seconds.negate();
        Kind kind = unit.group(1).isEmpty() ? Kind.CLOCK_VALUE : Kind.OFFSET;
        return new SvgTimeValue(Grammar.CSS, kind, source, seconds);
    }

    public enum Grammar { SVG, CSS }

    public enum Kind {
        CLOCK_VALUE,
        OFFSET,
        INDEFINITE,
        UNRESOLVED_EXPRESSION
    }

    public boolean isResolved() {
        return seconds != null;
    }
}
