package tech.kayys.aljabr.ml.statistics;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;

/**
 * Sample covariance and Pearson correlation for row-oriented observations.
 *
 * <p>Each row is an observation and each column is a variable. Columns are
 * scaled independently before centered products are accumulated. Constant
 * columns have undefined Pearson correlation, represented by {@code NaN}
 * in the corresponding row and column of the correlation matrix.</p>
 */
public final class MultivariateStatistics {
    private MultivariateStatistics() {
    }

    /**
     * Computes the unbiased sample covariance matrix (denominator n - 1).
     *
     * @param observations matrix shaped observations-by-variables
     * @return symmetric variables-by-variables covariance matrix
     */
    public static Matrix covariance(Matrix observations) {
        Prepared prepared = prepare(observations);
        int variables = observations.columns();
        double[][] result = new double[variables][variables];
        for (int left = 0; left < variables; left++) {
            for (int right = left; right < variables; right++) {
                double normalized = centeredProduct(prepared, left, right)
                        / (observations.rows() - 1.0);
                double value = scaleProduct(normalized,
                        prepared.scales[left], prepared.scales[right]);
                result[left][right] = value;
                result[right][left] = value;
            }
        }
        return Matrix.of(result);
    }

    /**
     * Computes the Pearson correlation matrix.
     *
     * <p>Correlation is invariant to each column's scale, so the calculation
     * uses normalized centered columns directly. A constant column produces
     * {@code NaN} correlations, including its diagonal entry.</p>
     */
    public static double[][] correlation(Matrix observations) {
        Prepared prepared = prepare(observations);
        int variables = observations.columns();
        double[][] result = new double[variables][variables];
        double[] sumSquares = new double[variables];
        for (int variable = 0; variable < variables; variable++) {
            sumSquares[variable] = centeredProduct(prepared, variable, variable);
        }

        for (int left = 0; left < variables; left++) {
            for (int right = left; right < variables; right++) {
                double denominator = Math.sqrt(sumSquares[left]) * Math.sqrt(sumSquares[right]);
                double value = denominator == 0.0
                        ? Double.NaN
                        : centeredProduct(prepared, left, right) / denominator;
                // Guard only round-off beyond the mathematical [-1, 1] range.
                value = Math.max(-1.0, Math.min(1.0, value));
                result[left][right] = value;
                result[right][left] = value;
            }
        }
        return result;
    }

    private static Prepared prepare(Matrix observations) {
        Objects.requireNonNull(observations, "observations");
        if (observations.rows() < 2) {
            throw new IllegalArgumentException("at least two observations are required");
        }
        int rows = observations.rows();
        int columns = observations.columns();
        double[] scales = new double[columns];
        double[] means = new double[columns];

        for (int column = 0; column < columns; column++) {
            for (int row = 0; row < rows; row++) {
                scales[column] = Math.max(scales[column],
                        Math.abs(observations.get(row, column)));
            }
            if (scales[column] == 0.0) continue;

            double sum = 0.0;
            double compensation = 0.0;
            for (int row = 0; row < rows; row++) {
                double adjusted = observations.get(row, column) / scales[column] - compensation;
                double next = sum + adjusted;
                compensation = (next - sum) - adjusted;
                sum = next;
            }
            means[column] = sum / rows;
        }
        return new Prepared(observations, scales, means);
    }

    private static double centeredProduct(Prepared prepared, int left, int right) {
        if (prepared.scales[left] == 0.0 || prepared.scales[right] == 0.0) return 0.0;
        double sum = 0.0;
        double compensation = 0.0;
        for (int row = 0; row < prepared.observations.rows(); row++) {
            double x = prepared.observations.get(row, left) / prepared.scales[left]
                    - prepared.means[left];
            double y = prepared.observations.get(row, right) / prepared.scales[right]
                    - prepared.means[right];
            double adjusted = Math.fma(x, y, 0.0) - compensation;
            double next = sum + adjusted;
            compensation = (next - sum) - adjusted;
            sum = next;
        }
        return sum;
    }

    private static double scaleProduct(double factor, double first, double second) {
        if (factor == 0.0 || first == 0.0 || second == 0.0) return 0.0;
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

    private record Prepared(Matrix observations, double[] scales, double[] means) {
    }
}
