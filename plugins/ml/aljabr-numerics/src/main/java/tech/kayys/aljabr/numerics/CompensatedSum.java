package tech.kayys.aljabr.numerics;

import java.util.Objects;

/**
 * Compensated accumulator for finite double-precision sums and dot products.
 *
 * <p>Neumaier compensation retains low-order bits that ordinary sequential
 * addition can lose. {@link #addProduct(double, double)} also recovers the
 * rounding residual of each finite product using {@link Math#fma(double, double, double)}.</p>
 *
 * <p>By default ({@link NonFinitePolicy#REJECT}), this accumulator rejects
 * non-finite operands and unrepresentable intermediates without changing the
 * accumulator state. When constructed with {@link NonFinitePolicy#ALLOW},
 * non-finite inputs and IEEE-754 overflows propagate using standard floating-point
 * rules.</p>
 */
public final class CompensatedSum {
    private final NonFinitePolicy nonFinitePolicy;
    private double sum;
    private double correction;

    /** Creates an accumulator that rejects non-finite values and overflow. */
    public CompensatedSum() {
        this(NonFinitePolicy.REJECT);
    }

    /** Creates an accumulator with the specified non-finite value policy. */
    public CompensatedSum(NonFinitePolicy nonFinitePolicy) {
        this.nonFinitePolicy = Objects.requireNonNull(nonFinitePolicy, "nonFinitePolicy");
    }

    /** Adds one value according to this accumulator's {@link NonFinitePolicy}. */
    public void add(double value) {
        if (nonFinitePolicy == NonFinitePolicy.ALLOW) {
            if (!Double.isFinite(value) || !Double.isFinite(sum)) {
                sum += value;
                correction = 0.0;
                return;
            }
            double next = sum + value;
            if (Math.abs(sum) >= Math.abs(value)) {
                correction += (sum - next) + value;
            } else {
                correction += (value - next) + sum;
            }
            sum = next;
            return;
        }

        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("summands must be finite");
        }

        double next = sum + value;
        if (!Double.isFinite(next)) {
            throw new IllegalArgumentException("intermediate sum is not representable in double precision");
        }

        double adjustment = Math.abs(sum) >= Math.abs(value)
                ? (sum - next) + value
                : (value - next) + sum;
        double nextCorrection = correction + adjustment;
        if (!Double.isFinite(nextCorrection)) {
            throw new IllegalArgumentException("compensation is not representable in double precision");
        }

        // Commit only after every intermediate has been validated.
        sum = next;
        correction = nextCorrection;
    }

    /**
     * Adds the product of two finite values, including the product's rounding
     * residual when the rounded product is representable.
     */
    public void addProduct(double left, double right) {
        if (nonFinitePolicy == NonFinitePolicy.ALLOW) {
            double product = left * right;
            if (!Double.isFinite(product)) {
                add(product);
                return;
            }
            double residual = Math.fma(left, right, -product);
            add(product);
            if (residual != 0.0) {
                add(residual);
            }
            return;
        }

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

    /** Returns the compensated sum, rejecting an unrepresentable result under {@link NonFinitePolicy#REJECT}. */
    public double value() {
        double result = sum + correction;
        if (nonFinitePolicy == NonFinitePolicy.REJECT && !Double.isFinite(result)) {
            throw new IllegalArgumentException("sum is not representable in double precision");
        }
        return result;
    }
}
