package tech.kayys.aljabr.spi.model.ir;

import java.util.Objects;

/**
 * One inspectable operation required to transfer an AMIR value into a target
 * representation. Paths use RFC 6901 JSON Pointer syntax.
 */
public record TransformationStep(
        String path,
        Action action,
        String sourceRepresentation,
        String targetRepresentation,
        String rationale) {

    public TransformationStep {
        path = requireText(path, "path");
        if (!path.startsWith("/")) {
            throw new IllegalArgumentException("path must be an absolute JSON Pointer");
        }
        Objects.requireNonNull(action, "action must not be null");
        sourceRepresentation = requireText(sourceRepresentation, "sourceRepresentation");
        targetRepresentation = requireText(targetRepresentation, "targetRepresentation");
        rationale = requireText(rationale, "rationale");
    }

    public enum Action {
        /** Transfer the source representation without changing it. */
        PRESERVE,
        /** Change structural metadata while retaining the represented values. */
        REWRITE,
        /** Convert values into a different target representation. */
        CONVERT,
        /** Expand quantized values into a higher precision representation. */
        DEQUANTIZE,
        /** The target cannot represent this value and it will not be transferred. */
        OMIT
    }

    private static String requireText(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value.trim();
    }
}
