package tech.kayys.aljabr.numerics;

/**
 * Compensated accumulator for finite double-precision sums and dot products.
 *
 * <p>Neumaier compensation retains low-order bits that ordinary sequential
 * addition can lose. {@link #addProduct(double, double)} also recovers the
 * rounding residual of each finite product using {@link Math#fma(double, double, double)}.</p>
 *
 * <p>This accumulator improves rounding error; it does not extend the
 * representable range of {@code double}. A non-finite final result is rejected.</p>
 */
public final class CompensatedSum {
    private double sum;
    private double correction;

    /** Adds one finite value. */
    public void add(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("summands must be finite");
        }
        double next = sum + value;
        if (Math.abs(sum) >= Math.abs(value)) {
            correction += (sum - next) + value;
        } else {
            correction += (value - next) + sum;
        }
        sum = next;
    }

    /**
     * Adds the product of two finite values, including the product's rounding
     * residual when the rounded product is representable.
     */
    public void addProduct(double left, double right) {
        if (!Double.isFinite(left) || !Double.isFinite(right)) {
            throw new IllegalArgumentException("product operands must be finite");
        }
        double product = left * right;
        if (!Double.isFinite(product)) {
            throw new IllegalArgumentException("product is not representable in double precision");
        }
        double residual = Math.fma(left, right, -product);
        add(product);
        if (residual != 0.0) {
            add(residual);
        }
    }

    /** Returns the compensated sum, rejecting an unrepresentable result. */
    public double value() {
        double result = sum + correction;
        if (!Double.isFinite(result)) {
            throw new IllegalArgumentException("sum is not representable in double precision");
        }
        return result;
    }
}
