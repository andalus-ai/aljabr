package tech.kayys.aljabr.spi.model.ir;

<<<<<<< HEAD
import java.util.Objects;

/**
 * Immutable result of format compatibility preflight.
 *
 * <p>A plan is descriptive only; it does not execute conversion or imply that
 * a writer has been invoked.
=======
import java.util.List;
import java.util.Objects;

/**
 * Immutable, inspectable result of format compatibility preflight.
 *
 * <p>A plan is descriptive only; it does not execute conversion or imply that
 * a writer has been invoked. Transformation steps are supplied by the target
 * capability provider that owns the representation rules.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public record ConversionPlan(
        ModelIdentity sourceIdentity,
        String sourceFormat,
        String targetFormat,
<<<<<<< HEAD
        CompatibilityReport compatibility) {
=======
        CompatibilityReport compatibility,
        List<TransformationStep> transformations) {

    /** Source-compatible constructor for callers that only provide fidelity. */
    public ConversionPlan(
            ModelIdentity sourceIdentity,
            String sourceFormat,
            String targetFormat,
            CompatibilityReport compatibility) {
        this(sourceIdentity, sourceFormat, targetFormat, compatibility, List.of());
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    public ConversionPlan {
        Objects.requireNonNull(sourceIdentity, "sourceIdentity must not be null");
        sourceFormat = requireText(sourceFormat, "sourceFormat");
        targetFormat = requireText(targetFormat, "targetFormat");
        Objects.requireNonNull(compatibility, "compatibility must not be null");
<<<<<<< HEAD
=======
        transformations = List.copyOf(Objects.requireNonNull(
                transformations, "transformations must not be null"));
        transformations.forEach(step -> Objects.requireNonNull(step, "transformation must not be null"));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    /** True when the target can accept the model, possibly with explicit losses. */
    public boolean isConvertible() {
        return compatibility.fidelity() != CompatibilityReport.ConversionFidelity.UNSUPPORTED;
    }

<<<<<<< HEAD
    /** True when callers must explicitly acknowledge a partial-fidelity plan. */
=======
    /** True when callers must explicitly acknowledge a PARTIAL-fidelity plan. */
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    public boolean requiresAcknowledgement() {
        return compatibility.fidelity() == CompatibilityReport.ConversionFidelity.PARTIAL;
    }

    /** True only when the target reports full semantic and metadata fidelity. */
    public boolean isLossless() {
        return compatibility.fidelity() == CompatibilityReport.ConversionFidelity.FULL;
    }

    private static String requireText(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value.trim();
    }
}
