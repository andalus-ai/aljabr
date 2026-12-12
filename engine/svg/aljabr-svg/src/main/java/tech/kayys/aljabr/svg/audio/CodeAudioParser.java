package tech.kayys.aljabr.svg.audio;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.xml.stream.XMLInputFactory;
import javax.xml.stream.XMLStreamConstants;
import javax.xml.stream.XMLStreamException;
import javax.xml.stream.XMLStreamReader;
import tech.kayys.aljabr.svg.SvgInspectionException;

/**
 * Parses the documented CodeAudio subset from an SVG document.
 *
 * <p>This parser deliberately preserves band envelopes as data. The paper
 * describes their interpolation and stochastic fill at a high level but does
 * not specify the PRNG/seed and all band synthesis details needed for a
 * bit-compatible background decoder.</p>
 */
public final class CodeAudioParser {
    private static final Pattern PROFILE_SIZE = Pattern.compile("(?:^|-)h(\\d+)(?:-|$)");
    private static final Pattern PROFILE_RATE = Pattern.compile("(?:^|-)r(\\d+)(?:-|$)");
    private static final Pattern RUN = Pattern.compile("(\\d+):(-?\\d+(?:,-?\\d+){0,15})");
    private final Limits limits;

    public CodeAudioParser() {
        this(Limits.defaults());
    }

    public CodeAudioParser(Limits limits) {
        this.limits = java.util.Objects.requireNonNull(limits, "limits");
    }

    public CodeAudioDocument parse(byte[] svg) {
        java.util.Objects.requireNonNull(svg, "svg");
        if (svg.length > limits.maximumBytes()) {
            throw new SvgInspectionException("CodeAudio document exceeds maximum byte size");
        }
        return parse(new ByteArrayInputStream(svg));
    }

    public CodeAudioDocument parse(InputStream input) {
        byte[] bytes = readBounded(input);
        XMLInputFactory factory = XMLInputFactory.newFactory();
        set(factory, XMLInputFactory.SUPPORT_DTD, false);
        set(factory, "javax.xml.stream.isSupportingExternalEntities", false);
        set(factory, XMLInputFactory.IS_REPLACING_ENTITY_REFERENCES, false);
        factory.setXMLResolver((publicID, systemID, baseURI, namespace) -> {
            throw new XMLStreamException("External XML resolution is disabled");
        });

        try {
            XMLStreamReader reader = factory.createXMLStreamReader(new ByteArrayInputStream(bytes), StandardCharsets.UTF_8.name());
            try {
                return scan(reader);
            } finally {
                reader.close();
            }
        } catch (XMLStreamException e) {
            throw new SvgInspectionException("Invalid CodeAudio SVG/XML document", e);
        }
    }

    private CodeAudioDocument scan(XMLStreamReader reader) throws XMLStreamException {
        int rate = -1, samples = -1, transformSize = -1;
        String profile = null;
        List<CodeAudioDocument.Frame> frames = new ArrayList<>();
        List<CodeAudioDocument.Band> bands = new ArrayList<>();
        Deque<Double> gains = new ArrayDeque<>();
        gains.push(0.0);
        int depth = 0;

        while (reader.hasNext()) {
            int event = reader.next();
            if (event == XMLStreamConstants.DTD || event == XMLStreamConstants.ENTITY_REFERENCE) {
                throw new SvgInspectionException("DTD and entity content are forbidden in CodeAudio documents");
            }
            if (event == XMLStreamConstants.START_ELEMENT) {
                depth++;
                if (depth > limits.maximumDepth()) throw new SvgInspectionException("CodeAudio nesting limit exceeded");
                String name = reader.getLocalName().toLowerCase(Locale.ROOT);
                if ("audio".equals(name)) {
                    if (rate != -1) throw new SvgInspectionException("Multiple CodeAudio audio roots are not supported");
                    rate = integerAttribute(reader, "rate", -1);
                    samples = integerAttribute(reader, "samples", -1);
                    profile = attribute(reader, "profile");
                    transformSize = profileSize(profile);
                    int profileRate = profileRate(profile);
                    if (rate <= 0 || samples < 0 || transformSize <= 0 || profile == null || !profile.contains("q9") || profileRate != rate) {
                        throw new SvgInspectionException("CodeAudio requires valid rate, samples and an mdct profile containing hN");
                    }
                    if ((long) samples > (long) rate * limits.maximumDurationSeconds()) {
                        throw new SvgInspectionException("CodeAudio duration exceeds configured limit");
                    }
                } else if ("g".equals(name)) {
                    double parentGain = gains.peek();
                    String gain = attribute(reader, "gainDb");
                    gains.push(gain == null ? parentGain : finiteDouble(gain, "gainDb"));
                } else if ("cosine".equals(name)) {
                    if (rate < 0) throw new SvgInspectionException("cosine must be inside an audio element");
                    if (frames.size() >= limits.maximumFrames()) throw new SvgInspectionException("CodeAudio frame limit exceeded");
                    double at = seconds(requiredAttribute(reader, "at"));
                    double offset = optionalDouble(attribute(reader, "gainOffsetDb"), 0.0, "gainOffsetDb");
                    String bins = requiredAttribute(reader, "bins");
                    double framePosition = at * rate / transformSize;
                    if (Math.abs(framePosition - Math.rint(framePosition)) > 1e-6) {
                        throw new SvgInspectionException("CodeAudio frame timestamp is not on the profile hop grid");
                    }
                    List<CodeAudioDocument.CoefficientRun> runs = parseRuns(bins);
                    for (CodeAudioDocument.CoefficientRun run : runs) {
                        if (run.firstBin() + run.quantizedCoefficients().size() > transformSize) {
                            throw new SvgInspectionException("CodeAudio coefficient run exceeds the MDCT bin range");
                        }
                    }
                    frames.add(new CodeAudioDocument.Frame(at, offset, gains.peek(), runs));
                } else if ("band".equals(name)) {
                    if (rate < 0) throw new SvgInspectionException("band must be inside an audio element");
                    int low = integerAttribute(reader, "lo", -1);
                    int high = integerAttribute(reader, "hi", -1);
                    if (low < 0 || high < low || high >= transformSize) {
                        throw new SvgInspectionException("CodeAudio band range exceeds the MDCT bin range");
                    }
                    bands.add(new CodeAudioDocument.Band(low, high, parseKnots(requiredAttribute(reader, "knots"))));
                    if (bands.size() > limits.maximumBands()) throw new SvgInspectionException("CodeAudio band limit exceeded");
                }
            } else if (event == XMLStreamConstants.END_ELEMENT) {
                if ("g".equalsIgnoreCase(reader.getLocalName()) && gains.size() > 1) gains.pop();
                depth--;
            }
        }
        if (rate < 0) throw new SvgInspectionException("No CodeAudio <audio> element found");
        return new CodeAudioDocument(rate, samples, profile, transformSize, frames, bands);
    }

    private List<CodeAudioDocument.CoefficientRun> parseRuns(String value) {
        List<CodeAudioDocument.CoefficientRun> result = new ArrayList<>();
        String trimmed = value.trim();
        if (trimmed.isEmpty()) throw new SvgInspectionException("Empty CodeAudio bins attribute");
        for (String token : trimmed.split("\\s+")) {
            Matcher matcher = RUN.matcher(token);
            if (!matcher.matches()) throw new SvgInspectionException("Invalid CodeAudio bin run: " + token);
            int first = Integer.parseInt(matcher.group(1));
            List<Integer> coefficients = new ArrayList<>();
            for (String coefficient : matcher.group(2).split(",")) {
                int q = Integer.parseInt(coefficient);
                if (q < -9 || q > 9) throw new SvgInspectionException("q9 coefficient is outside [-9,9]");
                coefficients.add(q);
            }
            result.add(new CodeAudioDocument.CoefficientRun(first, coefficients));
            if (result.size() > limits.maximumRunsPerFrame()) throw new SvgInspectionException("Too many coefficient runs in a frame");
        }
        return result;
    }

    private List<CodeAudioDocument.EnvelopeKnot> parseKnots(String value) {
        List<CodeAudioDocument.EnvelopeKnot> result = new ArrayList<>();
        for (String token : value.trim().split("\\s+")) {
            int separator = token.indexOf(':');
            if (separator <= 0 || separator == token.length() - 1) {
                throw new SvgInspectionException("Invalid CodeAudio band knot: " + token);
            }
            result.add(new CodeAudioDocument.EnvelopeKnot(
                    seconds(token.substring(0, separator)),
                    finiteDouble(token.substring(separator + 1), "band level")));
            if (result.size() > limits.maximumKnotsPerBand()) throw new SvgInspectionException("Too many band envelope knots");
        }
        if (result.isEmpty()) throw new SvgInspectionException("CodeAudio band must contain at least one knot");
        double previous = -1;
        for (CodeAudioDocument.EnvelopeKnot knot : result) {
            if (knot.timeSeconds() <= previous) throw new SvgInspectionException("CodeAudio band knots must be strictly time-ordered");
            previous = knot.timeSeconds();
        }
        return result;
    }

    private static int profileRate(String profile) {
        if (profile == null) return -1;
        Matcher matcher = PROFILE_RATE.matcher(profile);
        return matcher.find() ? Integer.parseInt(matcher.group(1)) : -1;
    }

    private static int profileSize(String profile) {
        if (profile == null) return -1;
        Matcher matcher = PROFILE_SIZE.matcher(profile);
        return matcher.find() ? Integer.parseInt(matcher.group(1)) : -1;
    }

    private static double seconds(String value) {
        String normalized = value.trim();
        if (normalized.endsWith("s")) normalized = normalized.substring(0, normalized.length() - 1);
        return finiteDouble(normalized, "time");
    }

    private static double finiteDouble(String value, String name) {
        try {
            double parsed = Double.parseDouble(value);
            if (!Double.isFinite(parsed)) throw new NumberFormatException();
            return parsed;
        } catch (NumberFormatException e) {
            throw new SvgInspectionException("Invalid CodeAudio " + name + ": " + value, e);
        }
    }

    private static double optionalDouble(String value, double fallback, String name) {
        return value == null ? fallback : finiteDouble(value, name);
    }

    private static int integerAttribute(XMLStreamReader reader, String name, int fallback) {
        String value = attribute(reader, name);
        if (value == null) return fallback;
        try { return Integer.parseInt(value); }
        catch (NumberFormatException e) { throw new SvgInspectionException("Invalid integer attribute " + name, e); }
    }

    private static String requiredAttribute(XMLStreamReader reader, String name) {
        String value = attribute(reader, name);
        if (value == null || value.isBlank()) throw new SvgInspectionException("Missing CodeAudio attribute " + name);
        return value;
    }

    private static String attribute(XMLStreamReader reader, String name) {
        return reader.getAttributeValue(null, name);
    }

    private byte[] readBounded(InputStream input) {
        java.util.Objects.requireNonNull(input, "input");
        try {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int total = 0, count;
            while ((count = input.read(buffer)) != -1) {
                total += count;
                if (total > limits.maximumBytes()) throw new SvgInspectionException("CodeAudio document exceeds maximum byte size");
                output.write(buffer, 0, count);
            }
            return output.toByteArray();
        } catch (IOException e) {
            throw new SvgInspectionException("Could not read CodeAudio source", e);
        }
    }

    private static void set(XMLInputFactory factory, String property, Object value) {
        try { factory.setProperty(property, value); }
        catch (IllegalArgumentException e) { throw new IllegalStateException("XML parser lacks security property " + property, e); }
    }

    public record Limits(int maximumBytes, int maximumDepth, int maximumDurationSeconds,
                         int maximumFrames, int maximumBands, int maximumRunsPerFrame,
                         int maximumKnotsPerBand) {
        public Limits {
            if (maximumBytes < 1 || maximumDepth < 1 || maximumDurationSeconds < 1
                    || maximumFrames < 1 || maximumBands < 1 || maximumRunsPerFrame < 1
                    || maximumKnotsPerBand < 1) throw new IllegalArgumentException("All limits must be positive");
        }
        public static Limits defaults() {
            return new Limits(8 * 1024 * 1024, 128, 600, 20_000, 64, 512, 100_000);
        }
    }
}
