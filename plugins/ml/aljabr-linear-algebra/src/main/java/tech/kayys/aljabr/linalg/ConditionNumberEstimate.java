package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Describes the numerical method used to produce a matrix condition estimate.
 *
 * <p>No method represented here provides a certified bound. Hager-style
 * estimates are useful diagnostics but may underestimate the exact condition
 * number.</p>
 *
 * @param norm matrix norm used for the condition number
 * @param value estimated or exactly computed condition number
 * @param method method used to obtain the value
 */
public record ConditionNumberEstimate(Norm norm, double value, Method method) {
    public ConditionNumberEstimate {
        Objects.requireNonNull(norm, "norm");
        Objects.requireNonNull(method, "method");
        if (Double.isNaN(value) || value < 0.0)
            throw new IllegalArgumentException("value must be non-negative");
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

    /**
     * Condition estimates are not certified bounds, including when the
     * reported value was obtained through an exact diagnostic path.
     */
    public boolean certified() {
        return false;
    }
}
