package tech.kayys.aljabr.numerics;

/** Common floating-point formats and practical comparison tolerances. */
public enum NumericalPrecision {
    FLOAT32(new Tolerance(1.0e-6, 1.0e-5)),
    FLOAT64(new Tolerance(1.0e-12, 1.0e-10));

    private final Tolerance defaultTolerance;

    NumericalPrecision(Tolerance defaultTolerance) {
        this.defaultTolerance = defaultTolerance;
    }

    public Tolerance defaultTolerance() {
        return defaultTolerance;
    }

<<<<<<< HEAD
=======
    /**
     * Default scale-aware tolerance for numerical factorization and rank tests.
     * Unlike {@link #defaultTolerance()}, this has no fixed absolute floor, so
     * uniformly scaling a well-conditioned matrix does not change its rank.
     */
    public Tolerance defaultFactorizationTolerance() {
        return Tolerance.relativeOnly(defaultTolerance.relative());
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    public int bits() {
        return this == FLOAT32 ? Float.SIZE : Double.SIZE;
    }
}
