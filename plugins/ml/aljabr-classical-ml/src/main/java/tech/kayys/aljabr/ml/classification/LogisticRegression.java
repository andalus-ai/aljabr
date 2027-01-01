package tech.kayys.aljabr.ml.classification;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.metrics.ClassificationMetrics;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * L2-regularized binary logistic regression solved via damped Newton-Raphson
 * (iteratively reweighted least squares, IRLS) backed by Aljabr's SVD solver.
 *
 * <p>Minimizes the negative log-likelihood plus {@code 0.5 * l2 * ||w||_2^2}.
 * The intercept term is never penalized. Solving each Newton step via SVD avoids
 * normal-equation instability on correlated or rank-deficient features.</p>
 */
public final class LogisticRegression {
    private final Vector coefficients;
    private final double intercept;
    private final double l2;
    private final int featureCount;
    private final int iterations;
    private final boolean converged;

    private LogisticRegression(
            Vector coefficients, double intercept, double l2, int iterations, boolean converged) {
        this.coefficients = coefficients;
        this.intercept = intercept;
        this.l2 = l2;
        this.featureCount = coefficients.size();
        this.iterations = iterations;
        this.converged = converged;
    }

    public static LogisticRegression fit(Matrix features, int[] binaryLabels) {
        return fit(features, binaryLabels, 1.0, true, 100, 1.0e-8);
    }

    public static LogisticRegression fit(
            Matrix features, int[] binaryLabels, double l2,
            boolean fitIntercept, int maxIterations, double stepTolerance) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(binaryLabels, "binaryLabels");
        int n = features.rows();
        int d = features.columns();
        if (n == 0 || d == 0) {
            throw new IllegalArgumentException("features must contain observations and columns");
        }
        if (n != binaryLabels.length) {
            throw new IllegalArgumentException("label count must equal feature row count");
        }
        if (!Double.isFinite(l2) || l2 < 0.0) {
            throw new IllegalArgumentException("l2 must be finite and non-negative");
        }
        if (maxIterations < 1) {
            throw new IllegalArgumentException("maxIterations must be >= 1");
        }
        if (!Double.isFinite(stepTolerance) || stepTolerance <= 0.0) {
            throw new IllegalArgumentException("stepTolerance must be finite and positive");
        }
        for (int i = 0; i < n; i++) {
            if (binaryLabels[i] != 0 && binaryLabels[i] != 1) {
                throw new IllegalArgumentException("binary labels must be 0 or 1 at index " + i);
            }
        }

        int params = d + (fitIntercept ? 1 : 0);
        double[] beta = new double[params];
        double[][] design = new double[n][params];
        for (int i = 0; i < n; i++) {
            int offset = 0;
            if (fitIntercept) design[i][offset++] = 1.0;
            for (int j = 0; j < d; j++) {
                double val = features.get(i, j);
                if (!Double.isFinite(val)) {
                    throw new IllegalArgumentException(
                            "feature value must be finite at (" + i + ", " + j + ")");
                }
                design[i][offset + j] = val;
            }
        }

        Tolerance svdTol = NumericalPrecision.FLOAT64.defaultFactorizationTolerance();
        double[] grad = new double[params];
        double[][] hessian = new double[params][params];
        double currentLoss = loss(design, binaryLabels, beta, l2, fitIntercept);
        boolean converged = false;
        int iter = 0;

        for (iter = 1; iter <= maxIterations; iter++) {
            java.util.Arrays.fill(grad, 0.0);
            for (double[] row : hessian) java.util.Arrays.fill(row, 0.0);

            for (int i = 0; i < n; i++) {
                double z = dot(design[i], beta);
                double p = sigmoid(z);
                double r = p - binaryLabels[i];
                double w = Math.max(p * (1.0 - p), 1.0e-12);
                double[] xi = design[i];
                for (int j = 0; j < params; j++) {
                    grad[j] = Math.fma(xi[j], r, grad[j]);
                    double wxi = w * xi[j];
                    for (int k = j; k < params; k++) {
                        hessian[j][k] = Math.fma(wxi, xi[k], hessian[j][k]);
                    }
                }
            }

            int startPenalized = fitIntercept ? 1 : 0;
            for (int j = startPenalized; j < params; j++) {
                grad[j] += l2 * beta[j];
                hessian[j][j] += l2;
            }
            // Tiny ridge jitter for guaranteed positive definiteness on separable data.
            for (int j = 0; j < params; j++) {
                hessian[j][j] += 1.0e-10;
                for (int k = 0; k < j; k++) {
                    hessian[j][k] = hessian[k][j];
                }
            }

            SingularValueDecomposition svd = SingularValueDecomposition.factor(Matrix.of(hessian), svdTol);
            double[] step = svd.solve(Vector.of(grad)).toArray();

            // Backtracking Armijo line search.
            double alpha = 1.0;
            double[] candidate = new double[params];
            double stepNorm = 0.0;
            double directional = 0.0;
            for (int j = 0; j < params; j++) {
                stepNorm = Math.max(stepNorm, Math.abs(step[j]));
                directional = Math.fma(grad[j], -step[j], directional);
            }
            if (stepNorm <= stepTolerance) {
                converged = true;
                break;
            }

            boolean accepted = false;
            for (int ls = 0; ls < 20; ls++) {
                for (int j = 0; j < params; j++) {
                    candidate[j] = beta[j] - alpha * step[j];
                }
                double nextLoss = loss(design, binaryLabels, candidate, l2, fitIntercept);
                if (Double.isFinite(nextLoss) && nextLoss <= currentLoss + 1.0e-4 * alpha * directional) {
                    System.arraycopy(candidate, 0, beta, 0, params);
                    currentLoss = nextLoss;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted || alpha * stepNorm <= stepTolerance) {
                converged = accepted;
                break;
            }
        }

        double intercept = fitIntercept ? beta[0] : 0.0;
        double[] coeffs = new double[d];
        System.arraycopy(beta, fitIntercept ? 1 : 0, coeffs, 0, d);
        return new LogisticRegression(Vector.of(coeffs), intercept, l2, iter, converged);
    }

    public double[] predictProba(Matrix features) {
        validateFeatures(features);
        int n = features.rows();
        double[] probs = new double[n];
        for (int i = 0; i < n; i++) {
            double z = intercept;
            for (int j = 0; j < featureCount; j++) {
                z = Math.fma(coefficients.get(j), features.get(i, j), z);
            }
            probs[i] = sigmoid(z);
        }
        return probs;
    }

    public int[] predict(Matrix features) {
        return predict(features, 0.5);
    }

    public int[] predict(Matrix features, double threshold) {
        double[] probs = predictProba(features);
        int[] labels = new int[probs.length];
        for (int i = 0; i < probs.length; i++) {
            labels[i] = probs[i] >= threshold ? 1 : 0;
        }
        return labels;
    }

    public double score(Matrix features, int[] actualLabels) {
        return ClassificationMetrics.accuracy(actualLabels, predict(features));
    }

    public Vector coefficients() {
        return coefficients;
    }

    public double intercept() {
        return intercept;
    }

    public double l2() {
        return l2;
    }

    public int iterations() {
        return iterations;
    }

    public boolean converged() {
        return converged;
    }

    private void validateFeatures(Matrix features) {
        Objects.requireNonNull(features, "features");
        if (features.columns() != featureCount) {
            throw new IllegalArgumentException(
                    "expected " + featureCount + " feature columns, got " + features.columns());
        }
    }

    private static double loss(
            double[][] design, int[] labels, double[] beta, double l2, boolean fitIntercept) {
        CompensatedSum sum = new CompensatedSum();
        for (int i = 0; i < design.length; i++) {
            double z = dot(design[i], beta);
            // Numerically stable log(1 + exp(z)) - y * z
            double softplus = z > 0.0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
            sum.add(softplus - labels[i] * z);
        }
        if (l2 > 0.0) {
            int start = fitIntercept ? 1 : 0;
            for (int j = start; j < beta.length; j++) {
                sum.add(0.5 * l2 * beta[j] * beta[j]);
            }
        }
        return sum.value();
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s = Math.fma(a[i], b[i], s);
        return s;
    }

    private static double sigmoid(double z) {
        if (z >= 0.0) {
            double e = Math.exp(-z);
            return 1.0 / (1.0 + e);
        } else {
            double e = Math.exp(z);
            return e / (1.0 + e);
        }
    }
}
