package tech.kayys.aljabr.linalg;

/**
 * A condition-related diagnostic paired with the quantity it represents.
 * Different kinds must not be compared as though they were the same
 * mathematical condition number.
 *
 * @param kind interpretation of the diagnostic
 * @param value non-negative diagnostic value; positive infinity denotes an
 *              unbounded or unavailable finite estimate
 */
public record ConditioningEstimate(Kind kind, double value) {

    public ConditioningEstimate {
        if (kind == null) throw new NullPointerException("kind");
        if (Double.isNaN(value) || value < 1.0)
            throw new IllegalArgumentException("value must be at least one and not NaN");
    }

    /** Compatibility fallback for third-party result implementations without a typed classification. */
    public static ConditioningEstimate unspecified(double value) {
        return new ConditioningEstimate(Kind.UNSPECIFIED, value);
    }

    /** Ratio of largest to smallest retained triangular diagonal magnitude. */
    public static ConditioningEstimate triangularDiagonalSpread(double value) {
        return new ConditioningEstimate(Kind.TRIANGULAR_DIAGONAL_SPREAD, value);
    }

    /** Ratio of largest to smallest retained singular value. */
    public static ConditioningEstimate retainedSingularSpectrum(double value) {
        return new ConditioningEstimate(Kind.RETAINED_SINGULAR_SPECTRUM, value);
    }

    public enum Kind {
        /** Legacy or external implementation has not classified its diagnostic. */
        UNSPECIFIED,
        /** Low-cost indicator from the triangular factor; not a matrix condition number. */
        TRIANGULAR_DIAGONAL_SPREAD,
        /** Spectral condition number restricted to singular directions retained by the rank tolerance. */
        RETAINED_SINGULAR_SPECTRUM
    }
}
