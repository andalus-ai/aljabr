package tech.kayys.aljabr.svg;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;

/**
 * Immutable, non-evaluating view of one CSS {@code @keyframes} rule.
 *
 * <p>Selectors and declaration values remain source-level strings. This type
 * does not perform cascade resolution, interpolation, timing or playback.</p>
 */
public record SvgCssKeyframes(String name, List<Frame> frames, String source) {

    public SvgCssKeyframes {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(source, "source");
        frames = List.copyOf(frames);
    }

    /** Extracts complete standard and WebKit-prefixed keyframe rules. */
    public static List<SvgCssKeyframes> parse(String stylesheet) {
        Objects.requireNonNull(stylesheet, "stylesheet");
        List<SvgCssKeyframes> result = new ArrayList<>();
        int cursor = 0;
        while (cursor < stylesheet.length()) {
            int at = findKeyframes(stylesheet, cursor);
            if (at < 0) break;
            int nameStart = skipWhitespace(stylesheet, at + keyframesTokenLength(stylesheet, at));
            int nameEnd = identifierEnd(stylesheet, nameStart);
            if (nameEnd == nameStart) {
                cursor = at + 1;
                continue;
            }
            String name = stylesheet.substring(nameStart, nameEnd);
            int open = skipWhitespace(stylesheet, nameEnd);
            if (open >= stylesheet.length() || stylesheet.charAt(open) != '{') {
                cursor = nameEnd;
                continue;
            }
            int close = matchingBrace(stylesheet, open);
            if (close < 0) break;
            String source = stylesheet.substring(at, close + 1);
            List<Frame> frames = parseFrames(stylesheet.substring(open + 1, close));
            result.add(new SvgCssKeyframes(name, frames, source));
            cursor = close + 1;
        }
        return List.copyOf(result);
    }

    private static List<Frame> parseFrames(String body) {
        List<Frame> frames = new ArrayList<>();
        int cursor = 0;
        while (cursor < body.length()) {
            cursor = skipTrivia(body, cursor);
            if (cursor >= body.length()) break;
            int open = findOpeningBrace(body, cursor);
            if (open < 0) break;
            int close = matchingBrace(body, open);
            if (close < 0) break;
            String selector = body.substring(cursor, open).trim();
            if (!selector.isEmpty()) {
                List<Declaration> declarations = parseDeclarations(body.substring(open + 1, close));
                frames.add(new Frame(selector, declarations));
            }
            cursor = close + 1;
        }
        return List.copyOf(frames);
    }

    private static List<Declaration> parseDeclarations(String body) {
        List<Declaration> result = new ArrayList<>();
        for (String item : splitTopLevel(body, ';')) {
            String declaration = item.trim();
            if (declaration.isEmpty()) continue;
            int colon = topLevelColon(declaration);
            if (colon <= 0) continue;
            String property = declaration.substring(0, colon).trim();
            String value = declaration.substring(colon + 1).trim();
            if (!property.isEmpty() && !value.isEmpty()) {
                result.add(new Declaration(property, value));
            }
        }
        return List.copyOf(result);
    }

    private static List<String> splitTopLevel(String value, char separator) {
        List<String> parts = new ArrayList<>();
        int start = 0, depth = 0;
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
                parts.add(value.substring(start, i));
                start = i + 1;
            }
        }
        parts.add(value.substring(start));
        return parts;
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

    private static int findOpeningBrace(String value, int start) {
        char quote = 0;
        for (int i = start; i < value.length(); i++) {
            char c = value.charAt(i);
            if (quote != 0) {
                if (c == '\\\\') i++;
                else if (c == quote) quote = 0;
            } else if (c == '\'' || c == '"') quote = c;
            else if (c == '{') return i;
            else if (c == '}') return -1;
        }
        return -1;
    }

    private static int matchingBrace(String value, int open) {
        int depth = 0;
        char quote = 0;
        boolean comment = false;
        for (int i = open; i < value.length(); i++) {
            char c = value.charAt(i);
            if (comment) {
                if (c == '*' && i + 1 < value.length() && value.charAt(i + 1) == '/') {
                    comment = false;
                    i++;
                }
                continue;
            }
            if (quote != 0) {
                if (c == '\\\\') i++;
                else if (c == quote) quote = 0;
            } else if (c == '/' && i + 1 < value.length() && value.charAt(i + 1) == '*') {
                comment = true;
                i++;
            } else if (c == '\'' || c == '"') quote = c;
            else if (c == '{') depth++;
            else if (c == '}' && --depth == 0) return i;
        }
        return -1;
    }

    private static int skipTrivia(String value, int start) {
        int i = start;
        while (i < value.length()) {
            if (Character.isWhitespace(value.charAt(i))) i++;
            else if (i + 1 < value.length() && value.charAt(i) == '/' && value.charAt(i + 1) == '*') {
                int end = value.indexOf("*/", i + 2);
                if (end < 0) return value.length();
                i = end + 2;
            } else break;
        }
        return i;
    }

    private static int findKeyframes(String value, int start) {
        char quote = 0;
        for (int i = start; i < value.length(); i++) {
            char c = value.charAt(i);
            if (quote != 0) {
                if (c == '\\\\') i++;
                else if (c == quote) quote = 0;
                continue;
            }
            if (c == '/' && i + 1 < value.length() && value.charAt(i + 1) == '*') {
                int end = value.indexOf("*/", i + 2);
                if (end < 0) return -1;
                i = end + 1;
                continue;
            }
            if (c == '\'' || c == '"') {
                quote = c;
                continue;
            }
            if (c == '@' && (value.regionMatches(true, i, "@keyframes", 0, 10)
                    || value.regionMatches(true, i, "@-webkit-keyframes", 0, 18))) {
                int length = value.regionMatches(true, i, "@-webkit-keyframes", 0, 18) ? 18 : 10;
                int end = i + length;
                if (end == value.length() || !Character.isLetterOrDigit(value.charAt(end))
                        && value.charAt(end) != '-' && value.charAt(end) != '_') return i;
            }
        }
        return -1;
    }

    private static int keyframesTokenLength(String value, int at) {
        return value.regionMatches(true, at, "@-webkit-keyframes", 0, 18) ? 18 : 10;
    }

    private static int identifierEnd(String value, int start) {
        int i = start;
        while (i < value.length()) {
            char c = value.charAt(i);
            if (Character.isLetterOrDigit(c) || c == '_' || c == '-') i++;
            else break;
        }
        return i;
    }

    private static int skipWhitespace(String value, int start) {
        int i = start;
        while (i < value.length() && Character.isWhitespace(value.charAt(i))) i++;
        return i;
    }

    public record Frame(String selector, List<Declaration> declarations) {
        public Frame {
            Objects.requireNonNull(selector, "selector");
            declarations = List.copyOf(declarations);
        }

        /**
         * Returns parsed selector tokens while preserving the original selector
         * list in {@link #selector()}. Unsupported selectors remain unresolved.
         */
        public List<SvgCssKeyframeSelector> selectors() {
            return splitTopLevel(selector, ',').stream()
                    .map(String::trim)
                    .map(SvgCssKeyframeSelector::parse)
                    .toList();
        }
    }

    public record Declaration(String property, String value) {
        public Declaration {
            Objects.requireNonNull(property, "property");
            Objects.requireNonNull(value, "value");
        }
    }
}
