package tech.kayys.aljabr.ml.statistics;

/**
 * Shared exponent-scaled multiplication for statistics results.
 *
 * <p>Keeping the factors separate avoids intermediate overflow or underflow
 * when the final variance or covariance is representable. Subnormal operands
 * are normalized explicitly because {@link Math#getExponent(double)} reports
 * the same exponent for every subnormal value.</p>
 */
final class StatisticsScaling {
    private static final int SUBNORMAL_SHIFT = 54;

    private StatisticsScaling() {
    }

    /**
     * Multiplies three finite factors without forming an overflowing or
     * underflowing intermediate product.
     *
     * @param factor first factor, which may be signed
     * @param left second factor
     * @param right third factor
     * @param quantity name used in an overflow diagnostic
     * @return the representable product, or zero if the exact result
     *         underflows the double-precision range
     * @throws ArithmeticException if an input or result is non-finite
     */
    static double product(double factor, double left, double right, String quantity) {
        if (!Double.isFinite(factor) || !Double.isFinite(left) || !Double.isFinite(right)) {
            throw new ArithmeticException(quantity + " factors must be finite");
        }
        if (factor == 0.0 || left == 0.0 || right == 0.0) {
            return 0.0;
        }

        Scaled first = decompose(factor);
        Scaled second = decompose(left);
        Scaled third = decompose(right);
        double mantissa = first.mantissa * second.mantissa * third.mantissa;
        double result = Math.scalb(mantissa,
                first.exponent + second.exponent + third.exponent);
        if (!Double.isFinite(result)) {
            throw new ArithmeticException(quantity + " exceeds the finite double range");
        }
        return result;
    }

    private static Scaled decompose(double value) {
        int exponent;
        if (Math.abs(value) < Double.MIN_NORMAL) {
            exponent = Math.getExponent(Math.scalb(value, SUBNORMAL_SHIFT)) - SUBNORMAL_SHIFT;
        } else {
            exponent = Math.getExponent(value);
        }
        return new Scaled(Math.scalb(value, -exponent), exponent);
    }

    private record Scaled(double mantissa, int exponent) {
    }
}
