package tech.kayys.aljabr.ml.statistics;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;

/**
 * Mutable, single-writer accumulator for streaming multivariate statistics.
 *
 * <p>Each observation contains one value per variable. Per-variable scaling
 * keeps the online means and co-moments in a bounded normalized domain, even
 * when variables have very different magnitudes. Independent worker-local
 * accumulators can be combined with {@link #merge(OnlineMultivariateStatistics)}.</p>
 *
 * <p>Instances are not thread-safe. The source of a merge is never modified.</p>
 */
public final class OnlineMultivariateStatistics {
    private final int dimension;
    private final double[] scales;
    private final double[] normalizedMeans;
    private final double[][] coMoments;
    private long count;

    /**
     * Creates an empty accumulator for a fixed number of variables.
     *
     * @param dimension number of variables, must be positive
     */
    public OnlineMultivariateStatistics(int dimension) {
        if (dimension <= 0) {
            throw new IllegalArgumentException("dimension must be positive");
        }
        this.dimension = dimension;
        this.scales = new double[dimension];
        this.normalizedMeans = new double[dimension];
        this.coMoments = new double[dimension][dimension];
    }

    /** Adds one finite observation. The input array is not retained. */
    public OnlineMultivariateStatistics add(double[] observation) {
        Objects.requireNonNull(observation, "observation");
        if (observation.length != dimension) {
            throw new IllegalArgumentException("observation dimension does not match accumulator");
        }
        if (count == Long.MAX_VALUE) {
            throw new ArithmeticException("observation count exceeds Long.MAX_VALUE");
        }
        for (int i = 0; i < dimension; i++) {
            if (!Double.isFinite(observation[i])) {
                throw new IllegalArgumentException("observation[" + i + "] must be finite");
            }
        }

        for (int i = 0; i < dimension; i++) {
            double magnitude = Math.abs(observation[i]);
            if (magnitude > scales[i]) {
                double ratio = scales[i] == 0.0 ? 0.0 : scales[i] / magnitude;
                normalizedMeans[i] *= ratio;
                for (int j = 0; j < dimension; j++) {
                    coMoments[i][j] *= ratio;
                    if (j != i) {
                        coMoments[j][i] *= ratio;
                    }
                }
                scales[i] = magnitude;
            }
        }

        double[] normalized = new double[dimension];
        double[] delta = new double[dimension];
        double[] nextMeans = new double[dimension];
        long nextCount = count + 1;
        for (int i = 0; i < dimension; i++) {
            normalized[i] = scales[i] == 0.0 ? 0.0 : observation[i] / scales[i];
            delta[i] = normalized[i] - normalizedMeans[i];
            nextMeans[i] = Math.fma(delta[i], 1.0 / nextCount, normalizedMeans[i]);
        }

        for (int i = 0; i < dimension; i++) {
            for (int j = i; j < dimension; j++) {
                double left = delta[i] * (normalized[j] - nextMeans[j]);
                double right = delta[j] * (normalized[i] - nextMeans[i]);
                double increment = 0.5 * (left + right);
                double updated = coMoments[i][j] + increment;
                coMoments[i][j] = updated;
                coMoments[j][i] = updated;
            }
        }
        System.arraycopy(nextMeans, 0, normalizedMeans, 0, dimension);
        count = nextCount;
        return this;
    }

    /** Adds observations in encounter order. */
    public OnlineMultivariateStatistics addAll(double[][] observations) {
        Objects.requireNonNull(observations, "observations");
        for (double[] observation : observations) {
            add(observation);
        }
        return this;
    }

    /**
     * Merges another accumulator using the parallel co-moment identity.
     * Both accumulators must have the same dimension.
     */
    public OnlineMultivariateStatistics merge(OnlineMultivariateStatistics other) {
        Objects.requireNonNull(other, "other");
        if (other.dimension != dimension) {
            throw new IllegalArgumentException("accumulator dimensions differ");
        }
        if (other.count == 0) {
            return this;
        }
        if (count == 0) {
            count = other.count;
            System.arraycopy(other.scales, 0, scales, 0, dimension);
            System.arraycopy(other.normalizedMeans, 0, normalizedMeans, 0, dimension);
            for (int i = 0; i < dimension; i++) {
                System.arraycopy(other.coMoments[i], 0, coMoments[i], 0, dimension);
            }
            return this;
        }
        if (Long.MAX_VALUE - count < other.count) {
            throw new ArithmeticException("merged observation count exceeds Long.MAX_VALUE");
        }

        long mergedCount = count + other.count;
        double[] leftMeans = new double[dimension];
        double[] rightMeans = new double[dimension];
        double[] leftRatios = new double[dimension];
        double[] rightRatios = new double[dimension];
        double[] delta = new double[dimension];
        double rightWeight = (double) other.count / mergedCount;
        double crossWeight = ((double) count / mergedCount) * other.count;

        for (int i = 0; i < dimension; i++) {
            double mergedScale = Math.max(scales[i], other.scales[i]);
            leftRatios[i] = mergedScale == 0.0 ? 0.0 : scales[i] / mergedScale;
            rightRatios[i] = mergedScale == 0.0 ? 0.0 : other.scales[i] / mergedScale;
            leftMeans[i] = normalizedMeans[i] * leftRatios[i];
            rightMeans[i] = other.normalizedMeans[i] * rightRatios[i];
            delta[i] = rightMeans[i] - leftMeans[i];
        }

        for (int i = 0; i < dimension; i++) {
            normalizedMeans[i] = Math.fma(delta[i], rightWeight, leftMeans[i]);
            scales[i] = Math.max(scales[i], other.scales[i]);
        }
        for (int i = 0; i < dimension; i++) {
            for (int j = i; j < dimension; j++) {
                double left = coMoments[i][j] * leftRatios[i] * leftRatios[j];
                double right = other.coMoments[i][j] * rightRatios[i] * rightRatios[j];
                double cross = delta[i] * delta[j] * crossWeight;
                double merged = left + right + cross;
                coMoments[i][j] = merged;
                coMoments[j][i] = merged;
            }
        }
        count = mergedCount;
        return this;
    }

    /** Number of observations accumulated. */
    public long count() {
        return count;
    }

    /** Number of variables represented by each observation. */
    public int dimension() {
        return dimension;
    }

    /** Whether no observations have been added. */
    public boolean isEmpty() {
        return count == 0;
    }

    /** Returns the arithmetic mean for each variable. */
    public double[] mean() {
        requireNonEmpty();
        double[] result = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            result[i] = normalizedMeans[i] * scales[i];
            if (!Double.isFinite(result[i])) {
                throw new ArithmeticException("mean exceeds the finite double range");
            }
        }
        return result;
    }

    /**
     * Returns the unbiased sample covariance matrix (denominator n - 1).
     *
     * @throws IllegalStateException if fewer than two observations exist
     * @throws ArithmeticException if a covariance is not representable
     */
    public Matrix covariance() {
        if (count < 2) {
            throw new IllegalStateException("at least two observations are required");
        }
        double[][] result = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = i; j < dimension; j++) {
                double normalized = coMoments[i][j] / (count - 1.0);
                double value = scaleProduct(normalized, scales[i], scales[j]);
                result[i][j] = value;
                result[j][i] = value;
            }
        }
        return Matrix.of(result);
    }

    /**
     * Returns the Pearson correlation matrix. Constant variables have
     * undefined correlations, represented by NaN including their diagonal.
     */
    public double[][] correlation() {
        if (count < 2) {
            throw new IllegalStateException("at least two observations are required");
        }
        double[][] result = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = i; j < dimension; j++) {
                double denominator = Math.sqrt(coMoments[i][i])
                        * Math.sqrt(coMoments[j][j]);
                double value = denominator == 0.0
                        ? Double.NaN
                        : coMoments[i][j] / denominator;
                value = Math.max(-1.0, Math.min(1.0, value));
                result[i][j] = value;
                result[j][i] = value;
            }
        }
        return result;
    }

    private void requireNonEmpty() {
        if (count == 0) {
            throw new IllegalStateException("cannot compute a mean from an empty accumulator");
        }
    }

    private static double scaleProduct(double factor, double first, double second) {
        if (factor == 0.0 || first == 0.0 || second == 0.0) {
            return 0.0;
        }
        int firstExponent = Math.getExponent(first);
        int secondExponent = Math.getExponent(second);
        int factorExponent = Math.getExponent(factor);
        double mantissa = Math.scalb(first, -firstExponent)
                * Math.scalb(second, -secondExponent)
                * Math.scalb(factor, -factorExponent);
        double result = Math.scalb(mantissa,
                firstExponent + secondExponent + factorExponent);
        if (!Double.isFinite(result)) {
            throw new ArithmeticException("covariance exceeds the finite double range");
        }
        return result;
    }
}
