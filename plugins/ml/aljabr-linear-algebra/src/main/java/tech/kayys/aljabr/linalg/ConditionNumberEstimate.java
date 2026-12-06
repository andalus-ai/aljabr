package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Describes the numerical method and iteration termination used to produce a
 * matrix condition estimate.
 *
 * <p>No method represented here provides a certified bound. Hager-style
 * estimates are useful diagnostics but may underestimate the exact condition
 * number. The termination reason describes only the bounded Hager iteration;
 * deterministic follow-up probes are still evaluated afterward.</p>
 *
 * @param norm matrix norm used for the condition number
 * @param value estimated or exactly computed condition number
 * @param method method used to obtain the value
 * @param iterations number of Hager-style iterations completed
 * @param termination reason the Hager-style iteration stopped
 */
public record ConditionNumberEstimate(
        Norm norm,
        double value,
        Method method,
        int iterations,
        Termination termination) {

    public ConditionNumberEstimate {
        Objects.requireNonNull(norm, "norm");
        Objects.requireNonNull(method, "method");
        Objects.requireNonNull(termination, "termination");
        if (Double.isNaN(value) || value < 0.0)
            throw new IllegalArgumentException("value must be non-negative");
        if (iterations < 0)
            throw new IllegalArgumentException("iterations must be non-negative");
        if (method != Method.HAGER_STYLE && iterations != 0)
            throw new IllegalArgumentException("iterations are only available for Hager-style estimates");
        if (method == Method.HAGER_STYLE && termination == Termination.NOT_APPLICABLE)
            throw new IllegalArgumentException("Hager-style estimates require a termination reason");
    }

    /** Retains the original three-argument construction form. */
    public ConditionNumberEstimate(Norm norm, double value, Method method) {
        this(norm, value, method, 0,
                method == Method.HAGER_STYLE ? Termination.ITERATION_LIMIT : Termination.NOT_APPLICABLE);
    }

    /** Condition-number norm. */
    public enum Norm {
        ONE,
        INFINITY
    }

    /** Numerical path used to obtain the reported value. */
    public enum Method {
        /** Exact diagnostic used directly for matrices of order at most two. */
        EXACT_SMALL_SYSTEM,
        /** Bounded Hager-style inverse-norm estimate. */
        HAGER_STYLE,
        /** Exact diagnostic used after an estimator probe was not representable. */
        EXACT_FALLBACK
    }

    /** Why the bounded Hager-style iteration ended. */
    public enum Termination {
        /** The duality test indicated that another coordinate probe would not improve the estimate. */
        DUALITY_GAP,
        /** The maximizing coordinate repeated, so the iteration would cycle. */
        REPEATED_INDEX,
        /** All eight allowed iterations completed. */
        ITERATION_LIMIT,
        /** No Hager iteration was run, or the iteration failed before a result was available. */
        NOT_APPLICABLE
    }

    /**
     * Condition estimates are not certified bounds, including when the
     * reported value was obtained through an exact diagnostic path.
     */
    public boolean certified() {
        return false;
    }
}
