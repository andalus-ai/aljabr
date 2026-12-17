package tech.kayys.aljabr.svg;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Parser for the SVG transform-list grammar.
 *
 * <p>Recognizes matrix, translate, scale, rotate, skewX and skewY. Unknown or
 * malformed functions remain as unresolved source entries. No matrix
 * multiplication, coordinate conversion, or transform evaluation occurs.</p>
 */
public final class SvgTransformList {
    private static final Pattern NUMBER = Pattern.compile(
            "[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?");

    private SvgTransformList() {}

    public static List<SvgTransform> parse(String source) {
        Objects.requireNonNull(source, "source");
        List<SvgTransform> transforms = new ArrayList<>();
        int cursor = 0;
        while (cursor < source.length()) {
            while (cursor < source.length()
                    && (Character.isWhitespace(source.charAt(cursor)) || source.charAt(cursor) == ',')) {
                cursor++;
            }
            if (cursor == source.length()) break;

            int start = cursor;
            while (cursor < source.length()
                    && (Character.isLetter(source.charAt(cursor)) || source.charAt(cursor) == '-')) {
                cursor++;
            }
            if (cursor == start) {
                transforms.add(unresolved("", source.substring(start)));
                break;
            }

            String name = source.substring(start, cursor);
            while (cursor < source.length() && Character.isWhitespace(source.charAt(cursor))) cursor++;
            if (cursor >= source.length() || source.charAt(cursor) != '(') {
                transforms.add(unresolved(name, source.substring(start)));
                break;
            }

            int open = cursor++;
            int close = source.indexOf(')', cursor);
            if (close < 0) {
                transforms.add(unresolved(name, source.substring(start)));
                break;
            }
            String raw = source.substring(start, close + 1);
            String argumentsSource = source.substring(open + 1, close);
            List<BigDecimal> arguments = parseArguments(argumentsSource);
            SvgTransform.Kind kind = kind(name);
            if (kind == SvgTransform.Kind.UNRESOLVED || arguments == null || !validArity(kind, arguments.size())) {
                transforms.add(unresolved(name, raw));
            } else {
                transforms.add(new SvgTransform(kind, name, raw, arguments));
            }
            cursor = close + 1;
            if (cursor < source.length() && !Character.isWhitespace(source.charAt(cursor))
                    && source.charAt(cursor) != ','
                    && !Character.isLetter(source.charAt(cursor))) {
                transforms.add(unresolved("", source.substring(cursor)));
                break;
            }
        }
        return List.copyOf(transforms);
    }

    private static List<BigDecimal> parseArguments(String source) {
        List<BigDecimal> values = new ArrayList<>();
        Matcher matcher = NUMBER.matcher(source);
        int cursor = 0;
        while (matcher.find()) {
            String separator = source.substring(cursor, matcher.start());
            if (!validSeparator(separator, cursor == 0)) return null;
            try {
                values.add(new BigDecimal(matcher.group()));
            } catch (NumberFormatException invalid) {
                return null;
            }
            cursor = matcher.end();
        }
        if (values.isEmpty() || !validTrailingSeparator(source.substring(cursor))) return null;
        return List.copyOf(values);
    }

    private static boolean validSeparator(String gap, boolean first) {
        if (gap.isEmpty()) return !first;
        boolean commaSeen = false;
        for (int i = 0; i < gap.length(); i++) {
            char c = gap.charAt(i);
            if (c == ',') {
                if (first || commaSeen) return false;
                commaSeen = true;
            } else if (!Character.isWhitespace(c)) {
                return false;
            }
        }
        return true;
    }

    private static boolean validTrailingSeparator(String gap) {
        for (int i = 0; i < gap.length(); i++) {
            if (!Character.isWhitespace(gap.charAt(i))) return false;
        }
        return true;
    }

    private static boolean validArity(SvgTransform.Kind kind, int count) {
        return switch (kind) {
            case MATRIX -> count == 6;
            case TRANSLATE, SCALE -> count == 1 || count == 2;
            case ROTATE -> count == 1 || count == 3;
            case SKEW_X, SKEW_Y -> count == 1;
            case UNRESOLVED -> false;
        };
    }

    private static SvgTransform.Kind kind(String name) {
        return switch (name) {
            case "matrix" -> SvgTransform.Kind.MATRIX;
            case "translate" -> SvgTransform.Kind.TRANSLATE;
            case "scale" -> SvgTransform.Kind.SCALE;
            case "rotate" -> SvgTransform.Kind.ROTATE;
            case "skewX" -> SvgTransform.Kind.SKEW_X;
            case "skewY" -> SvgTransform.Kind.SKEW_Y;
            default -> SvgTransform.Kind.UNRESOLVED;
        };
    }

    private static SvgTransform unresolved(String name, String source) {
        return new SvgTransform(SvgTransform.Kind.UNRESOLVED, name, source, List.of());
    }
}
