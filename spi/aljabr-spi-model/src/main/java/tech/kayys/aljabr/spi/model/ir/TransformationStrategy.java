package tech.kayys.aljabr.spi.model.ir;

import java.io.IOException;

/**
 * Executes one planned AMIR representation change.
 *
 * <p>The strategy context is deliberately generic: format adapters define a
 * context that exposes their bounded-memory payload and metadata operations,
 * while the SPI remains independent of concrete container writers.
 *
 * @param <C> format-adapter execution context
 */
public interface TransformationStrategy<C> {

    /** Stable identifier used for diagnostics and duplicate registration checks. */
    String id();

    /**
     * Returns whether this strategy owns the supplied operation for this
     * source/target format pair.
     */
    boolean supports(String sourceFormat, String targetFormat, TransformationStep step);

    /**
     * Applies the supplied planned operation using the adapter-owned context.
     *
     * @throws IOException when the operation cannot be completed
     */
    void execute(TransformationStep step, C context) throws IOException;
}
