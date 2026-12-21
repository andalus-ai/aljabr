package tech.kayys.aljabr.ml.decomposition;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Bounded-memory, centered Frequent-Directions PCA trainer.
 *
 * <p>The mutable trainer is single-writer and not thread-safe. It retains a
 * 2ℓ-by-d compression buffer, a feature mean and scalar scale/sum-of-squares
 * state; it never retains observations. Its fitted model is approximate.</p>
 */
public final class FrequentDirectionsPCA {
    private final int featureCount;
    private final int sketchSize;
    private final int componentCount;
    private final Sketch sketch;
    private final double[] mean;
    private final ScaledSquares totalScatter = new ScaledSquares();
    private long count;

    /**
     * Creates a centered-only trainer. Require {@code 0 < componentCount <
     * sketchSize <= featureCount}.
     */
    public FrequentDirectionsPCA(int featureCount, int sketchSize, int componentCount) {
        if (featureCount < 1) throw new IllegalArgumentException("featureCount must be positive");
        if (sketchSize < 2 || sketchSize > featureCount) {
            throw new IllegalArgumentException("sketchSize must be between 2 and featureCount");
        }
        if (componentCount < 1 || componentCount >= sketchSize) {
            throw new IllegalArgumentException("componentCount must be between 1 and sketchSize - 1");
        }
        this.featureCount = featureCount;
        this.sketchSize = sketchSize;
        this.componentCount = componentCount;
        this.sketch = new Sketch(sketchSize, featureCount);
        this.mean = new double[featureCount];
    }

    /** Adds one observation and returns this trainer. */
    public FrequentDirectionsPCA add(double[] observation) {
        Objects.requireNonNull(observation, "observation");
        if (observation.length != featureCount) {
            throw new IllegalArgumentException("observation feature count must equal " + featureCount);
        }
        for (int j = 0; j < featureCount; j++) {
            if (!Double.isFinite(observation[j])) {
                throw new IllegalArgumentException("observation must be finite; found "
                        + observation[j] + " at (0, " + j + ")");
            }
        }
        if (count == Long.MAX_VALUE) throw new ArithmeticException("observation count overflow");
        if (count == 0) {
            System.arraycopy(observation, 0, mean, 0, featureCount);
            count = 1;
            return this;
        }

        long nextCount = count + 1;
        double factor = Math.sqrt((double) count / nextCount);
        double[] residualRow = new double[featureCount];
        double[] nextMean = new double[featureCount];
        for (int j = 0; j < featureCount; j++) {
            double residual = observation[j] - mean[j];
            double rowValue = factor * residual;
            double updatedMean = mean[j] + residual / nextCount;
            if (!Double.isFinite(residual) || !Double.isFinite(rowValue) || !Double.isFinite(updatedMean)) {
                throw new ArithmeticException("centered update is outside the finite double range at feature " + j);
            }
            residualRow[j] = rowValue;
            nextMean[j] = updatedMean;
        }
        // Validate all derived state before mutating the sketch or mean.
        sketch.append(residualRow);
        totalScatter.addNorm(residualRow);
        System.arraycopy(nextMean, 0, mean, 0, featureCount);
        count = nextCount;
        return this;
    }

    /** Adds all rows in observation order. */
    public FrequentDirectionsPCA addAll(double[][] observations) {
        Objects.requireNonNull(observations, "observations");
        for (double[] observation : observations) add(observation);
        return this;
    }

    /**
     * Merges another compatible trainer without mutating it. The between-worker
     * correction row is included, preserving centered scatter before sketching.
     */
    public FrequentDirectionsPCA merge(FrequentDirectionsPCA other) {
        Objects.requireNonNull(other, "other");
        if (other == this) throw new IllegalArgumentException("a trainer cannot be merged with itself");
        if (featureCount != other.featureCount || sketchSize != other.sketchSize
                || componentCount != other.componentCount) {
            throw new IllegalArgumentException("Frequent-Directions trainer configurations must match");
        }
        if (other.count == 0) return this;
        if (count == 0) {
            double[][] snapshot = other.sketch.snapshot();
            sketch.replace(snapshot);
            System.arraycopy(other.mean, 0, mean, 0, featureCount);
            totalScatter.copyFrom(other.totalScatter);
            count = other.count;
            return this;
        }
        if (Long.MAX_VALUE - count < other.count) throw new ArithmeticException("observation count overflow");
        long combinedCount = count + other.count;
        double leftWeight = (double) count / combinedCount;
        double rightWeight = (double) other.count / combinedCount;
        double correctionScale = Math.sqrt(leftWeight * other.count);
        double[] correction = new double[featureCount];
        double[] combinedMean = new double[featureCount];
        for (int j = 0; j < featureCount; j++) {
            double difference = mean[j] - other.mean[j];
            correction[j] = correctionScale * difference;
            combinedMean[j] = Math.fma(rightWeight, other.mean[j] - mean[j], mean[j]);
            if (!Double.isFinite(difference) || !Double.isFinite(correction[j])
                    || !Double.isFinite(combinedMean[j])) {
                throw new ArithmeticException("merged centered state is outside the finite double range at feature " + j);
            }
        }

        double[][] leftRows = sketch.snapshot();
        double[][] rightRows = other.sketch.snapshot();
        Sketch mergedSketch = new Sketch(sketchSize, featureCount);
        for (double[] row : leftRows) mergedSketch.append(row);
        for (double[] row : rightRows) mergedSketch.append(row);
        mergedSketch.append(correction);

        ScaledSquares mergedScatter = new ScaledSquares();
        mergedScatter.merge(totalScatter);
        mergedScatter.merge(other.totalScatter);
        mergedScatter.addNorm(correction);

        sketch.replace(mergedSketch.snapshot());
        System.arraycopy(combinedMean, 0, mean, 0, featureCount);
        totalScatter.copyFrom(mergedScatter);
        count = combinedCount;
        return this;
    }

    /** Fits an immutable PCA model using the configured retained component count. */
    public PrincipalComponentAnalysis fit() {
        if (count < 2) throw new IllegalStateException("PCA requires at least two observations");
        double totalNorm = totalScatter.norm();
        if (!Double.isFinite(totalNorm)) {
            throw new ArithmeticException("total centered scatter norm exceeds the finite double range");
        }
        return PrincipalComponentAnalysis.fitFromSketch(Vector.of(mean),
                Matrix.of(sketch.snapshot()), count, componentCount, totalNorm,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    /** Fits with an explicit SVD rank tolerance. */
    public PrincipalComponentAnalysis fit(Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        if (count < 2) throw new IllegalStateException("PCA requires at least two observations");
        double totalNorm = totalScatter.norm();
        if (!Double.isFinite(totalNorm)) {
            throw new ArithmeticException("total centered scatter norm exceeds the finite double range");
        }
        return PrincipalComponentAnalysis.fitFromSketch(Vector.of(mean),
                Matrix.of(sketch.snapshot()), count, componentCount, totalNorm, tolerance);
    }

    public long count() { return count; }
    public int featureCount() { return featureCount; }
    public int sketchSize() { return sketchSize; }
    public int componentCount() { return componentCount; }
    /** Number of completed buffered SVD compressions. */
    public long compressionCount() { return sketch.compressionCount; }
    /** Number of rows currently occupied in the internal 2ℓ-row buffer. */
    public int bufferedRowCount() { return sketch.usedRows; }

    private static final class Sketch {
        private final int ell;
        private final int columns;
        private double[][] rows;
        private int usedRows;
        private long compressionCount;

        private Sketch(int ell, int columns) {
            this.ell = ell;
            this.columns = columns;
            this.rows = new double[2 * ell][columns];
        }

        private void append(double[] row) {
            if (usedRows == rows.length) compress();
            rows[usedRows++] = row.clone();
            if (usedRows == rows.length) compress();
        }

        private void compress() {
            Matrix input = Matrix.of(rows);
            SingularValueDecomposition svd = SingularValueDecomposition.factor(input);
            double[] singular = svd.singularValues();
            double delta = singular.length >= ell ? square(singular[ell - 1]) : 0.0;
            double[][] compressed = new double[2 * ell][columns];
            for (int component = 0; component < ell; component++) {
                double sigmaSquared = square(singular[component]);
                double shrunk = Math.max(sigmaSquared - delta, 0.0);
                double magnitude = Math.sqrt(shrunk);
                for (int feature = 0; feature < columns; feature++) {
                    compressed[component][feature] = magnitude * svd.v().get(feature, component);
                    if (!Double.isFinite(compressed[component][feature])) {
                        throw new ArithmeticException("Frequent-Directions shrink produced a non-finite value");
                    }
                }
            }
            rows = compressed;
            usedRows = ell;
            compressionCount++;
        }

        private double[][] snapshot() {
            Sketch copy = new Sketch(ell, columns);
            copy.rows = new double[2 * ell][columns];
            for (int i = 0; i < usedRows; i++) copy.rows[i] = rows[i].clone();
            copy.usedRows = usedRows;
            copy.compressionCount = compressionCount;
            // Rows retained by a previous compression are already a valid sketch.
            // Only compress again when new rows have accumulated beyond that ℓ-row state.
            if (copy.usedRows > ell) copy.compress();
            return java.util.Arrays.copyOf(copy.rows, ell);
        }

        private void replace(double[][] snapshot) {
            rows = new double[2 * ell][columns];
            usedRows = 0;
            for (double[] row : snapshot) append(row);
        }

        private static double square(double value) {
            double result = value * value;
            if (!Double.isFinite(result)) throw new ArithmeticException("singular value square overflow");
            return result;
        }
    }

    /** LAPACK-style scaled sum of squares; mergeable without forming squares eagerly. */
    private static final class ScaledSquares {
        private double scale;
        private double sumSquares = 1.0;

        private void addNorm(double[] values) {
            for (double value : values) add(value);
        }

        private void add(double value) {
            double magnitude = Math.abs(value);
            if (magnitude == 0.0) return;
            if (scale < magnitude) {
                double ratio = scale / magnitude;
                sumSquares = 1.0 + sumSquares * ratio * ratio;
                scale = magnitude;
            } else {
                double ratio = magnitude / scale;
                sumSquares += ratio * ratio;
            }
        }

        private void merge(ScaledSquares other) {
            if (other.scale == 0.0) return;
            if (scale == 0.0) {
                copyFrom(other);
            } else if (scale < other.scale) {
                double ratio = scale / other.scale;
                sumSquares = other.sumSquares + sumSquares * ratio * ratio;
                scale = other.scale;
            } else {
                double ratio = other.scale / scale;
                sumSquares += other.sumSquares * ratio * ratio;
            }
        }

        private double norm() { return scale == 0.0 ? 0.0 : scale * Math.sqrt(sumSquares); }

        private void copyFrom(ScaledSquares other) {
            scale = other.scale;
            sumSquares = other.sumSquares;
        }
    }
}
