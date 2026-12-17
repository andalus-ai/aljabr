package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Source-preserving view of CSS animation longhand declarations.
 *
 * <p>Only explicit longhand properties are interpreted. The shorthand grammar,
 * cascade, variable substitution, list matching and animation execution are
 * deliberately outside this parser.</p>
 */
public record SvgCssAnimation(Map<String, String> declarations) {

    private static final List<String> PROPERTIES = List.of(
            "animation-name", "animation-duration", "animation-delay",
            "animation-iteration-count", "animation-direction", "animation-fill-mode",
            "animation-timing-function");

    public SvgCssAnimation {
        declarations = Map.copyOf(declarations);
    }

    /** Parses declaration text, retaining only recognized animation longhands. */
    public static SvgCssAnimation parse(String source) {
        Objects.requireNonNull(source, "source");
        Map<String, String> values = new LinkedHashMap<>();
        for (String item : splitTopLevel(source, ';')) {
            int colon = topLevelColon(item);
            if (colon < 1) continue;
            String property = item.substring(0, colon).trim().toLowerCase(Locale.ROOT);
            String value = item.substring(colon + 1).trim();
            if (PROPERTIES.contains(property) && !value.isEmpty()) values.put(property, value);
        }
        return new SvgCssAnimation(values);
    }

    public List<String> names() { return list("animation-name"); }

    public List<SvgTimeValue> durations() {
        return list("animation-duration").stream().map(SvgCssAnimation::parseNonNegativeTime).toList();
    }

    private static SvgTimeValue parseNonNegativeTime(String source) {
        SvgTimeValue parsed = SvgTimeValue.parseCss(source);
        if (parsed.seconds() != null && parsed.seconds().signum() < 0) {
            return new SvgTimeValue(SvgTimeValue.Grammar.CSS,
                    SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, source, null);
        }
        return parsed;
    }

    public List<SvgTimeValue> delays() {
        return list("animation-delay").stream().map(SvgTimeValue::parseCss).toList();
    }

    public List<IterationCount> iterationCounts() {
        return list("animation-iteration-count").stream().map(IterationCount::parse).toList();
    }

    public List<Keyword> directions() {
        return list("animation-direction").stream().map(v -> Keyword.parse(v,
                List.of("normal", "reverse", "alternate", "alternate-reverse"))).toList();
    }

    public List<Keyword> fillModes() {
        return list("animation-fill-mode").stream().map(v -> Keyword.parse(v,
                List.of("none", "forwards", "backwards", "both"))).toList();
    }

    /** Timing-function source tokens are retained without attempting cubic-bezier/steps evaluation. */
    public List<String> timingFunctions() { return list("animation-timing-function"); }

    private List<String> list(String property) {
        String value = declarations.get(property);
        return value == null ? List.of() : splitTopLevel(value, ',').stream().map(String::trim).toList();
    }

    private static List<String> splitTopLevel(String value, char separator) {
        List<String> result = new ArrayList<>();
        int depth = 0, start = 0;
        char quote = 0;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (quote != 0) {
                if (c == '\\\\') i++;
                else if (c == quote) quote = 0;
            } else if (c == '\'' || c == '"') quote = c;
            else if (c == '(') depth++;
            else if (c == ')') depth = Math.max(0, depth - 1);
            else if (c == separator && depth == 0) {
                result.add(value.substring(start, i));
                start = i + 1;
            }
        }
        result.add(value.substring(start));
        return result;
    }

    private static int topLevelColon(String value) {
        int depth = 0;
        char quote = 0;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (quote != 0) {
                if (c == '\\\\') i++;
                else if (c == quote) quote = 0;
            } else if (c == '\'' || c == '"') quote = c;
            else if (c == '(') depth++;
            else if (c == ')') depth = Math.max(0, depth - 1);
            else if (c == ':' && depth == 0) return i;
        }
        return -1;
    }

    public record IterationCount(Kind kind, String source, BigDecimal count) {
        public IterationCount {
            Objects.requireNonNull(kind, "kind");
            Objects.requireNonNull(source, "source");
            if ((kind == Kind.NUMERIC) != (count != null)) {
                throw new IllegalArgumentException("count is present only for numeric iteration values");
            }
            if (count != null && count.signum() < 0) throw new IllegalArgumentException("count must be non-negative");
        }

        static IterationCount parse(String source) {
            String value = source.trim();
            if (value.equalsIgnoreCase("infinite")) return new IterationCount(Kind.INFINITE, source, null);
            try {
                BigDecimal count = new BigDecimal(value);
                if (count.signum() >= 0) return new IterationCount(Kind.NUMERIC, source, count);
            } catch (NumberFormatException ignored) {
                // Preserve unsupported expressions below.
            }
            return new IterationCount(Kind.UNRESOLVED, source, null);
        }

        public enum Kind { NUMERIC, INFINITE, UNRESOLVED }
    }

    public record Keyword(Kind kind, String source) {
        public Keyword {
            Objects.requireNonNull(kind, "kind");
            Objects.requireNonNull(source, "source");
        }

        static Keyword parse(String source, List<String> supported) {
            String value = source.trim().toLowerCase(Locale.ROOT);
            return new Keyword(supported.contains(value) ? Kind.SUPPORTED : Kind.UNRESOLVED, source);
        }

        public enum Kind { SUPPORTED, UNRESOLVED }
    }
}
