package tech.kayys.aljabr.spi.model.ir;

/**
 * Preflight capability contract implemented by a target format adapter.
 *
 * <p>Assessment must be metadata-only: implementations must not read tensor
 * payload bytes, allocate output files, or mutate the source document.
 */
public interface TargetFormatCapability {

    /** Stable, case-insensitive target format identifier (for example, gguf). */
    String targetFormat();

    /**
     * Assesses whether the target can represent the source model and reports
     * every known loss, unsupported feature, or required transformation.
     */
    CompatibilityReport assess(ModelDescriptor source);
<<<<<<< HEAD
=======

    /**
     * Describes the concrete representation changes selected by this target.
     * Implementations must remain metadata-only and must not inspect payload bytes.
     *
     * <p>The default keeps existing third-party providers source-compatible.
     */
    default java.util.List<TransformationStep> planTransformations(ModelDescriptor source) {
        java.util.Objects.requireNonNull(source, "source must not be null");
        return java.util.List.of();
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
