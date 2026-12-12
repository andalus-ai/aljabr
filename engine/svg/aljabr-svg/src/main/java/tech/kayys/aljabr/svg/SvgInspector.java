package tech.kayys.aljabr.svg;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import javax.xml.stream.XMLInputFactory;
import javax.xml.stream.XMLResolver;
import javax.xml.stream.XMLStreamConstants;
import javax.xml.stream.XMLStreamException;
import javax.xml.stream.XMLStreamReader;

/**
 * Bounded, non-rendering SVG structure inspector.
 *
 * <p>Uses only the JDK StAX parser. DTDs, external entities and external
 * resolution are disabled. Parsing never evaluates scripts, CSS or animation.</p>
 */
public final class SvgInspector {
    public static final String SVG_NAMESPACE = "http://www.w3.org/2000/svg";

    private static final Set<String> ACTIVE_ELEMENTS =
            Set.of("script", "foreignobject", "iframe", "object", "embed");

    private final Limits limits;

    public SvgInspector() {
        this(Limits.defaults());
    }

    public SvgInspector(Limits limits) {
        this.limits = java.util.Objects.requireNonNull(limits, "limits");
    }

    public SvgInspection inspect(byte[] source) {
        java.util.Objects.requireNonNull(source, "source");
        if (source.length > limits.maximumBytes()) {
            throw new SvgInspectionException("SVG exceeds maximum byte size");
        }
        return inspect(new ByteArrayInputStream(source));
    }

    /** Inspects a document and rejects it if it violates the restricted untrusted-output profile. */
    public SvgInspection validateSafe(byte[] source) {
        SvgInspection inspection = inspect(source);
        if (!inspection.isSafeForRestrictedRendering()) {
            throw new SvgInspectionException("SVG violates restricted profile: " + inspection.securityFindings());
        }
        return inspection;
    }

    public SvgInspection inspect(InputStream source) {
        java.util.Objects.requireNonNull(source, "source");
        byte[] bytes = readBounded(source);
        XMLInputFactory factory = secureFactory();
        try {
            XMLStreamReader reader = factory.createXMLStreamReader(new ByteArrayInputStream(bytes));
            try {
                return scan(reader);
            } finally {
                reader.close();
            }
        } catch (XMLStreamException e) {
            throw new SvgInspectionException("Invalid or unsafe SVG/XML document", e);
        }
    }

    private byte[] readBounded(InputStream source) {
        try {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int total = 0;
            int count;
            while ((count = source.read(buffer)) != -1) {
                total += count;
                if (total > limits.maximumBytes()) {
                    throw new SvgInspectionException("SVG exceeds maximum byte size");
                }
                output.write(buffer, 0, count);
            }
            return output.toByteArray();
        } catch (IOException e) {
            throw new SvgInspectionException("Could not read SVG source", e);
        }
    }

    private XMLInputFactory secureFactory() {
        XMLInputFactory factory = XMLInputFactory.newFactory();
        set(factory, XMLInputFactory.SUPPORT_DTD, false);
        set(factory, "javax.xml.stream.isSupportingExternalEntities", false);
        set(factory, XMLInputFactory.IS_REPLACING_ENTITY_REFERENCES, false);
        factory.setXMLResolver((publicID, systemID, baseURI, namespace) -> {
            throw new XMLStreamException("External XML resolution is disabled");
        });
        return factory;
    }

    private static void set(XMLInputFactory factory, String property, Object value) {
        try {
            factory.setProperty(property, value);
        } catch (IllegalArgumentException e) {
            throw new IllegalStateException("XML parser does not support security property " + property, e);
        }
    }

    private SvgInspection scan(XMLStreamReader reader) throws XMLStreamException {
        int elements = 0, paths = 0, texts = 0, gradients = 0, animations = 0;
        int cosine = 0, bands = 0, depth = 0, maximumDepth = 0;
        int styleDepth = -1;
        StringBuilder styleText = new StringBuilder();
        String width = null, height = null, viewBox = null;
        boolean rootSeen = false;
        Set<String> names = new LinkedHashSet<>();
        List<String> findings = new ArrayList<>();
        List<SvgAnimation> animationDeclarations = new ArrayList<>();
        List<String> elementIds = new ArrayList<>();

        while (reader.hasNext()) {
            int event = reader.next();
            if (event == XMLStreamConstants.PROCESSING_INSTRUCTION
                    && "xml-stylesheet".equalsIgnoreCase(reader.getPITarget())) {
                findings.add("External stylesheet processing instruction is not allowed");
                continue;
            }
            if (event == XMLStreamConstants.DTD || event == XMLStreamConstants.ENTITY_REFERENCE) {
                findings.add("DTD/entity content is not allowed");
                continue;
            }
            if (event != XMLStreamConstants.START_ELEMENT) {
                if ((event == XMLStreamConstants.CHARACTERS || event == XMLStreamConstants.CDATA) && styleDepth >= 0) {
                    styleText.append(reader.getText());
                    if (styleText.length() > limits.maximumAttributeLength()) {
                        throw new SvgInspectionException("Embedded SVG style exceeds maximum length");
                    }
                }
                if (event == XMLStreamConstants.END_ELEMENT) {
                    if ("style".equalsIgnoreCase(reader.getLocalName()) && styleDepth == depth) {
                        String stylesheet = styleText.toString();
                        if (containsExternalCssReference(stylesheet)) {
                            findings.add("External CSS resource reference is not allowed");
                        }
                        if (containsKeyframesOrAnimation(stylesheet)) {
                            animationDeclarations.add(new SvgAnimation(
                                    SvgAnimation.Kind.CSS_KEYFRAMES_STYLESHEET,
                                    "style", null, Map.of(), stylesheet));
                        }
                        styleDepth = -1;
                        styleText.setLength(0);
                    }
                    if (!elementIds.isEmpty()) elementIds.remove(elementIds.size() - 1);
                    depth--;
                }
                continue;
            }

            depth++;
            maximumDepth = Math.max(maximumDepth, depth);
            if (depth > limits.maximumDepth()) {
                throw new SvgInspectionException("SVG exceeds maximum nesting depth");
            }
            elements++;
            if (elements > limits.maximumElements()) {
                throw new SvgInspectionException("SVG exceeds maximum element count");
            }

            String local = reader.getLocalName();
            String normalized = local.toLowerCase(Locale.ROOT);
            names.add(local);
            if (!rootSeen) {
                rootSeen = true;
                String namespace = reader.getNamespaceURI();
                if (!"svg".equals(local) || (namespace != null && !namespace.isEmpty()
                        && !SVG_NAMESPACE.equals(namespace))) {
                    throw new SvgInspectionException("Document root must be an SVG element");
                }
                width = attribute(reader, "width");
                height = attribute(reader, "height");
                viewBox = attribute(reader, "viewBox");
            }

            if ("path".equals(normalized)) paths++;
            if ("text".equals(normalized) || "textpath".equals(normalized)) texts++;
            if ("linearGradient".equals(local) || "radialGradient".equals(local)) gradients++;
            if (normalized.startsWith("animate") || "set".equals(normalized)) {
                animations++;
                Map<String, String> animationAttributes = attributes(reader);
                String targetId = elementIds.isEmpty() ? null : elementIds.get(elementIds.size() - 1);
                animationDeclarations.add(new SvgAnimation(
                        SvgAnimation.Kind.SVG_ANIMATION_ELEMENT, local, targetId,
                        animationAttributes, null));
            }
            String elementId = attribute(reader, "id");
            String inlineStyle = attribute(reader, "style");
            if (containsCssAnimation(inlineStyle)) {
                animationDeclarations.add(new SvgAnimation(
                        SvgAnimation.Kind.INLINE_CSS_ANIMATION, local, elementId,
                        Map.of("style", inlineStyle), inlineStyle));
            }
            elementIds.add(elementId);
            if ("cosine".equals(normalized)) cosine++;
            if ("band".equals(normalized)) bands++;
            if (ACTIVE_ELEMENTS.contains(normalized)) findings.add("Active element is not allowed: <" + local + ">");
            if ("style".equals(normalized)) styleDepth = depth;

            if (reader.getAttributeCount() > limits.maximumAttributesPerElement()) {
                throw new SvgInspectionException("SVG element exceeds maximum attribute count");
            }
            for (int i = 0; i < reader.getAttributeCount(); i++) {
                String name = reader.getAttributeLocalName(i);
                String value = reader.getAttributeValue(i);
                if (name.length() > limits.maximumAttributeLength()
                        || value.length() > limits.maximumAttributeLength()) {
                    throw new SvgInspectionException("SVG attribute exceeds maximum length");
                }
                String attribute = name.toLowerCase(Locale.ROOT);
                if (attribute.startsWith("on")) {
                    findings.add("Event-handler attribute is not allowed: " + name);
                }
                if ((attribute.equals("href") || attribute.equals("src"))
                        && isExternalReference(value)) {
                    findings.add("External resource reference is not allowed: " + name);
                }
                if (containsExternalCssReference(value)) {
                    findings.add("External CSS resource reference is not allowed");
                }
            }
        }

        if (!rootSeen) throw new SvgInspectionException("Empty XML document is not an SVG");
        return new SvgInspection(elements, paths, texts, gradients, animations,
                cosine, bands, maximumDepth, width, height, viewBox,
                List.copyOf(names), findings, animationDeclarations);
    }

    private static Map<String, String> attributes(XMLStreamReader reader) {
        Map<String, String> values = new LinkedHashMap<>();
        for (int i = 0; i < reader.getAttributeCount(); i++) {
            values.put(reader.getAttributeLocalName(i), reader.getAttributeValue(i));
        }
        return Map.copyOf(values);
    }

    private static boolean containsCssAnimation(String value) {
        if (value == null) return false;
        String css = value.toLowerCase(Locale.ROOT);
        return css.contains("animation:")
                || css.contains("animation-name:")
                || css.contains("animation-duration:");
    }

    private static boolean containsKeyframesOrAnimation(String value) {
        String css = value.toLowerCase(Locale.ROOT);
        return css.contains("@keyframes") || css.contains("animation:")
                || css.contains("animation-name:") || css.contains("animation-duration:")
                || css.contains("-webkit-animation");
    }

    private static String attribute(XMLStreamReader reader, String name) {
        return reader.getAttributeValue(null, name);
    }

    private static boolean isExternalReference(String value) {
        if (value == null || value.isBlank()) return false;
        String reference = value.trim();
        return !reference.startsWith("#");
    }

    private static boolean containsExternalCssReference(String value) {
        String css = value.toLowerCase(Locale.ROOT).replaceAll("\\s+", "");
        int index = css.indexOf("url(");
        while (index >= 0) {
            int end = css.indexOf(')', index + 4);
            if (end < 0) return true;
            String target = css.substring(index + 4, end).replace("\"", "").replace("'", "");
            if (!target.startsWith("#")) return true;
            index = css.indexOf("url(", end + 1);
        }
        return css.contains("@import");
    }

    public record Limits(int maximumBytes, int maximumDepth, int maximumElements,
                         int maximumAttributesPerElement, int maximumAttributeLength) {
        public Limits {
            if (maximumBytes < 1 || maximumDepth < 1 || maximumElements < 1
                    || maximumAttributesPerElement < 1 || maximumAttributeLength < 1) {
                throw new IllegalArgumentException("SVG limits must be positive");
            }
        }

        public static Limits defaults() {
            return new Limits(4 * 1024 * 1024, 128, 100_000, 128, 64 * 1024);
        }
    }
}
