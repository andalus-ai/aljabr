package tech.kayys.aljabr.linalg;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Eigenvalue-level diagnostics extracted from a real Schur form.
 *
 * <p>Complex-conjugate pairs are represented explicitly. Eigenvalues are
 * returned in Schur block order; no magnitude or algebraic sorting is implied.</p>
 */
public final class SchurSpectrum {
    private final List<ComplexEigenvalue> eigenvalues;
    private final double spectralRadius;
    private final double spectralAbscissa;
    private final double trace;
    private final double determinant;

    private SchurSpectrum(List<ComplexEigenvalue> eigenvalues, double spectralRadius,
                          double spectralAbscissa, double trace, double determinant) {
        this.eigenvalues = List.copyOf(eigenvalues);
        this.spectralRadius = spectralRadius;
        this.spectralAbscissa = spectralAbscissa;
        this.trace = trace;
        this.determinant = determinant;
    }

    public static SchurSpectrum of(RealSchurDecomposition decomposition) {
        return of(decomposition, NumericalPrecision.FLOAT64.defaultTolerance());
    }

    public static SchurSpectrum of(RealSchurDecomposition decomposition, Tolerance tolerance) {
        Objects.requireNonNull(decomposition, "decomposition");
        Objects.requireNonNull(tolerance, "tolerance");
        Matrix t = decomposition.schurForm();
        int n = t.rows();
        if (n != t.columns()) throw new IllegalArgumentException("Schur form must be square");

        double threshold = tolerance.absolute()
                + tolerance.relative() * t.normInfinity();
        List<ComplexEigenvalue> values = new ArrayList<>(n);
        double radius = 0.0;
        double abscissa = Double.NEGATIVE_INFINITY;
        double trace = 0.0;
        double determinant = 1.0;

        for (int i = 0; i < n;) {
            if (i + 1 < n && Math.abs(t.get(i + 1, i)) > threshold) {
                double a = t.get(i, i);
                double b = t.get(i, i + 1);
                double c = t.get(i + 1, i);
                double d = t.get(i + 1, i + 1);
                appendTwoByTwoEigenvalues(values, a, b, c, d);
                trace += a + d;
                determinant *= Math.fma(a, d, -b * c);
                i += 2;
            } else {
                double value = t.get(i, i);
                values.add(new ComplexEigenvalue(value, 0.0));
                trace += value;
                determinant *= value;
                i++;
            }
        }

        for (ComplexEigenvalue value : values) {
            radius = Math.max(radius, value.magnitude());
            abscissa = Math.max(abscissa, value.real());
        }
        return new SchurSpectrum(values, radius, abscissa, trace, determinant);
    }

    /**
     * Solves the characteristic polynomial after scaling the block to unit
     * magnitude. This avoids overflow in squared terms and underflow in the
     * product of off-diagonal entries. The real-root branch uses the
     * determinant-over-large-root identity to limit cancellation.
     */
    private static void appendTwoByTwoEigenvalues(List<ComplexEigenvalue> values,
                                                   double a, double b, double c, double d) {
        double scale = Math.max(Math.abs(a), Math.max(Math.abs(b),
                Math.max(Math.abs(c), Math.abs(d))));
        if (scale == 0.0) {
            values.add(new ComplexEigenvalue(0.0, 0.0));
            values.add(new ComplexEigenvalue(0.0, 0.0));
            return;
        }

        double an = a / scale;
        double bn = b / scale;
        double cn = c / scale;
        double dn = d / scale;
        double halfDifference = 0.5 * an - 0.5 * dn;
        double halfTrace = 0.5 * an + 0.5 * dn;
        double determinant = Math.fma(an, dn, -bn * cn);
        double discriminant = Math.fma(halfDifference, halfDifference, bn * cn);

        if (discriminant < 0.0) {
            double real = scale * halfTrace;
            double imaginary = scale * Math.sqrt(-discriminant);
            values.add(new ComplexEigenvalue(real, imaginary));
            values.add(new ComplexEigenvalue(real, -imaginary));
            return;
        }

        double root = Math.sqrt(discriminant);
        double largeRoot = halfTrace + Math.copySign(root, halfTrace == 0.0 ? 1.0 : halfTrace);
        double first = largeRoot;
        double second = largeRoot == 0.0
                ? halfTrace - root
                : determinant / largeRoot;
        values.add(new ComplexEigenvalue(scale * first, 0.0));
        values.add(new ComplexEigenvalue(scale * second, 0.0));
    }

    /** Eigenvalues in real-Schur block order; complex pairs are adjacent. */
    public List<ComplexEigenvalue> eigenvalues() { return eigenvalues; }

    /** Maximum absolute eigenvalue, useful for discrete-time stability checks. */
    public double spectralRadius() { return spectralRadius; }

    /** Largest real part of any eigenvalue, useful for continuous-time stability checks. */
    public double spectralAbscissa() { return spectralAbscissa; }

    /** Sum of eigenvalues, equal to the matrix trace up to rounding. */
    public double trace() { return trace; }

    /** Product of eigenvalues, equal to the matrix determinant up to rounding. */
    public double determinant() { return determinant; }
}
