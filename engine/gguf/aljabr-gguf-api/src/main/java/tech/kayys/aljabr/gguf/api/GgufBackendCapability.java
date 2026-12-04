package tech.kayys.aljabr.gguf.api;

import java.util.Map;
import java.util.Set;

/**
<<<<<<< HEAD
 * A backend's answer to "can you actually generate for this specific model?"
 *
 * <p>{@link GgufBackendProvider#probe} must answer this from GGUF header
 * metadata only (architecture string, tensor names/types, quantization
 * formats present) — never by loading full tensor data or running the
 * model — so that {@link GgufInferenceEngine}'s AUTO selection stays cheap
 * even for large models and can probe every available provider on every
 * load.</p>
 *
 * <p>{@code diagnostics} is an open bag for whatever readiness signals a
 * backend already tracks internally (e.g. the Java engine's
 * {@code rowDotReady} / {@code decoderTensorsReady} / {@code knownTensorTypeRatio}
 * flags) so they keep flowing through to {@code ModelHandle} metadata for
 * operational visibility, without the API module needing to know what any
 * particular backend tracks.</p>
=======
 * A backend's answer to whether it can execute a specific GGUF model.
 *
 * <p>Providers should derive this profile from inexpensive GGUF metadata and
 * tensor inventory inspection. Probing must not load full weights or execute
 * the model.</p>
 *
 * <p>The five-argument constructor is retained for source compatibility.
 * Legacy ready capabilities conservatively advertise text generation only;
 * providers must use the six-argument constructor to advertise other tasks.</p>
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public record GgufBackendCapability(
        boolean generationReady,
        String architecture,
        Set<String> quantizationTypes,
        String reason,
<<<<<<< HEAD
        Map<String, Object> diagnostics) {
=======
        Map<String, Object> diagnostics,
        GgufCapabilitySet capabilities) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    public GgufBackendCapability {
        quantizationTypes = quantizationTypes == null ? Set.of() : Set.copyOf(quantizationTypes);
        diagnostics = diagnostics == null ? Map.of() : Map.copyOf(diagnostics);
<<<<<<< HEAD
=======
        capabilities = capabilities == null
                ? (generationReady ? GgufCapabilitySet.textGeneration() : GgufCapabilitySet.none())
                : capabilities;
    }

    /**
     * Backward-compatible constructor for providers written against the
     * original five-component capability record.
     */
    public GgufBackendCapability(
            boolean generationReady,
            String architecture,
            Set<String> quantizationTypes,
            String reason,
            Map<String, Object> diagnostics) {
        this(generationReady, architecture, quantizationTypes, reason, diagnostics, null);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static GgufBackendCapability ready(
            String architecture, Set<String> quantizationTypes, Map<String, Object> diagnostics) {
<<<<<<< HEAD
        return new GgufBackendCapability(true, architecture, quantizationTypes, null, diagnostics);
=======
        return ready(architecture, quantizationTypes, diagnostics, GgufCapabilitySet.textGeneration());
    }

    public static GgufBackendCapability ready(
            String architecture,
            Set<String> quantizationTypes,
            Map<String, Object> diagnostics,
            GgufCapabilitySet capabilities) {
        return new GgufBackendCapability(
                true, architecture, quantizationTypes, null, diagnostics, capabilities);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static GgufBackendCapability notReady(
            String architecture, Set<String> quantizationTypes, String reason, Map<String, Object> diagnostics) {
<<<<<<< HEAD
        return new GgufBackendCapability(false, architecture, quantizationTypes, reason, diagnostics);
=======
        return new GgufBackendCapability(
                false, architecture, quantizationTypes, reason, diagnostics, GgufCapabilitySet.none());
    }

    public static GgufBackendCapability notReady(
            String architecture,
            Set<String> quantizationTypes,
            String reason,
            Map<String, Object> diagnostics,
            GgufCapabilitySet detectedCapabilities) {
        return new GgufBackendCapability(
                false, architecture, quantizationTypes, reason, diagnostics, detectedCapabilities);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }
}
