package tech.kayys.aljabr.linalg;

import java.util.List;
import tech.kayys.aljabr.numerics.StableNorm;

/**
 * Computes right eigenvectors of a real matrix from its real Schur form
 * {@code A = Q*T*Q^T}, in the manner of LAPACK's {@code xTREVC}.
 *
 * <p>For each eigenvalue {@code lambda} located in a diagonal block of the
 * quasi-upper-triangular {@code T}, an eigenvector {@code x} of {@code T} is
 * found by back substitution through the blocks above it, and the
 * eigenvector of {@code A} is {@code Q*x}. Complex arithmetic is used
 * throughout so that real and complex eigenvalues share one code path.</p>
 *
 * <p>Robustness rules (all documented behavior of this reference
 * implementation):</p>
 * <ul>
 *   <li>{@code T} is scaled to unit maximum magnitude first; eigenvectors are
 *       invariant under that scaling.</li>
 *   <li>A diagonal block {@code T_ii - lambda*I} that is numerically singular
 *       (repeated or clustered eigenvalues) has its pivot perturbed to
 *       {@code max(ulp*|lambda|, safe minimum)} instead of dividing by zero, as
 *       LAPACK does. Eigenvectors of defective eigenvalues are therefore
 *       finite but may be nearly parallel.</li>
 *   <li>Before each division the partial solution is rescaled whenever the
 *       quotient could exceed {@code 2^400}, so overflow never produces an
 *       infinity; components that become negligible relative to the dominant
 *       ones may underflow to zero.</li>
 *   <li>Each returned eigenvector has unit Euclidean norm. For a non-real
 *       eigenvector the component of largest magnitude is made real and
 *       positive.</li>
 * </ul>
 *
 * <p>This type is an internal collaborator of {@link EigenDecomposition}.</p>
 */
final class SchurEigenvectors {
    private static final double ULP = Math.ulp(1.0);
    /** Largest quotient magnitude tolerated before the partial solution is rescaled. */
    private static final double HUGE_QUOTIENT = 0x1.0p400;

    /** Eigenvector columns, aligned with the supplied eigenvalue list. */
    record Result(double[][] real, double[][] imaginary) {}

    private SchurEigenvectors() {}

    static Result compute(Matrix schur, Matrix orthogonal, List<Eigenvalue> eigenvalues) {
        int n = schur.rows();
        double[][] t = schur.toArray();
        double[][] q = orthogonal.toArray();
        double[][] vr = new double[n][n];
        double[][] vi = new double[n][n];

        double scale = 0.0;
        for (double[] row : t) for (double value : row) scale = Math.max(scale, Math.abs(value));
        if (scale == 0.0) {
            // T = 0, hence A = 0: every vector is an eigenvector; Q's columns are a valid orthonormal choice.
            for (int i = 0; i < n; i++) vr[i] = q[i].clone();
            return new Result(vr, vi);
        }
        for (double[] row : t) for (int j = 0; j < n; j++) row[j] /= scale;

        double safeMinimum = Double.MIN_NORMAL * (n / ULP);
        int e = 0;
        for (int k = 0; k < n;) {
            int size = (k + 1 < n && t[k + 1][k] != 0.0) ? 2 : 1;
            if (size == 1) {
                Eigenvalue lambda = eigenvalues.get(e);
                column(t, q, n, k, 1, lambda.real() / scale, lambda.imaginary() / scale, safeMinimum, vr, vi, e);
                e++;
            } else {
                Eigenvalue first = eigenvalues.get(e);
                if (first.imaginary() != 0.0) {
                    // Complex-conjugate pair: compute the eigenvector of the
                    // positive-imaginary eigenvalue and conjugate it.
                    column(t, q, n, k, 2, first.real() / scale, first.imaginary() / scale, safeMinimum, vr, vi, e);
                    for (int row = 0; row < n; row++) {
                        vr[row][e + 1] = vr[row][e];
                        vi[row][e + 1] = -vi[row][e];
                    }
                } else {
                    // A 2x2 block whose eigenvalues are both real.
                    Eigenvalue second = eigenvalues.get(e + 1);
                    column(t, q, n, k, 2, first.real() / scale, 0.0, safeMinimum, vr, vi, e);
                    column(t, q, n, k, 2, second.real() / scale, 0.0, safeMinimum, vr, vi, e + 1);
                }
                e += 2;
            }
            k += size;
        }
        return new Result(vr, vi);
    }

    /** Computes one eigenvector (for scaled eigenvalue {@code wr + i*wi}) and stores it as column {@code col}. */
    private static void column(double[][] t, double[][] q, int n, int k, int size,
                               double wr, double wi, double safeMinimum,
                               double[][] vr, double[][] vi, int col) {
        double[] xr = new double[n];
        double[] xi = new double[n];
        int top = k + size;
        double smin = Math.max(ULP * (Math.abs(wr) + Math.abs(wi)), safeMinimum);

        seedBlock(t, k, size, wr, wi, xr, xi);

        int i = k - 1;
        while (i >= 0) {
            int blockSize = (i >= 1 && t[i][i - 1] != 0.0) ? 2 : 1;
            int start = i - blockSize + 1;
            if (blockSize == 1) {
                solveOneByOne(t, i, top, wr, wi, smin, xr, xi);
            } else {
                solveTwoByTwo(t, start, top, wr, wi, smin, xr, xi);
            }
            i = start - 1;
        }

        double[] ur = new double[n];
        double[] ui = new double[n];
        for (int row = 0; row < n; row++) {
            double sr = 0.0;
            double si = 0.0;
            for (int c = 0; c < top; c++) {
                sr = Math.fma(q[row][c], xr[c], sr);
                si = Math.fma(q[row][c], xi[c], si);
            }
            ur[row] = sr;
            ui[row] = si;
        }
        normalize(ur, ui, wi != 0.0);
        for (int row = 0; row < n; row++) {
            vr[row][col] = ur[row];
            vi[row][col] = ui[row];
        }
    }

    /** Initializes the eigenvector entries belonging to the diagonal block of the eigenvalue itself. */
    private static void seedBlock(double[][] t, int k, int size, double wr, double wi, double[] xr, double[] xi) {
        if (size == 1) {
            xr[k] = 1.0;
            return;
        }
        double a = t[k][k];
        double b = t[k][k + 1];
        double c = t[k + 1][k];
        double d = t[k + 1][k + 1];
        // Two equivalent null vectors of (B - lambda*I): (b, lambda - a) from the
        // first row and (lambda - d, c) from the second. Take the larger to
        // avoid cancellation (neither can vanish because c != 0).
        double magnitudeFirst = Math.abs(b) + Math.abs(wr - a) + Math.abs(wi);
        double magnitudeSecond = Math.abs(wr - d) + Math.abs(wi) + Math.abs(c);
        double z0r;
        double z0i;
        double z1r;
        double z1i;
        if (magnitudeFirst >= magnitudeSecond) {
            z0r = b; z0i = 0.0; z1r = wr - a; z1i = wi;
        } else {
            z0r = wr - d; z0i = wi; z1r = c; z1i = 0.0;
        }
        double norm = Math.max(Math.abs(z0r) + Math.abs(z0i), Math.abs(z1r) + Math.abs(z1i));
        xr[k] = z0r / norm;
        xi[k] = z0i / norm;
        xr[k + 1] = z1r / norm;
        xi[k + 1] = z1i / norm;
    }

    private static void solveOneByOne(double[][] t, int row, int top, double wr, double wi, double smin,
                                      double[] xr, double[] xi) {
        double rhsR = 0.0;
        double rhsI = 0.0;
        for (int j = row + 1; j < top; j++) {
            rhsR = Math.fma(-t[row][j], xr[j], rhsR);
            rhsI = Math.fma(-t[row][j], xi[j], rhsI);
        }
        double denR = t[row][row] - wr;
        double denI = -wi;
        if (Math.abs(denR) + Math.abs(denI) < smin) {
            denR = smin;
            denI = 0.0;
        }
        double factor = rescaleFactor(rhsR, rhsI, Math.abs(denR) + Math.abs(denI));
        if (factor < 1.0) {
            scaleAll(xr, xi, top, factor);
            rhsR *= factor;
            rhsI *= factor;
        }
        double[] quotient = divide(rhsR, rhsI, denR, denI);
        xr[row] = quotient[0];
        xi[row] = quotient[1];
    }

    /** Solves {@code (T_bb - lambda*I) y = -T_{b,rest} x_rest} for a 2x2 diagonal block {@code b}. */
    private static void solveTwoByTwo(double[][] t, int start, int top, double wr, double wi, double smin,
                                      double[] xr, double[] xi) {
        int r0 = start;
        int r1 = start + 1;
        double rhs0r = 0.0;
        double rhs0i = 0.0;
        double rhs1r = 0.0;
        double rhs1i = 0.0;
        for (int j = r1 + 1; j < top; j++) {
            rhs0r = Math.fma(-t[r0][j], xr[j], rhs0r);
            rhs0i = Math.fma(-t[r0][j], xi[j], rhs0i);
            rhs1r = Math.fma(-t[r1][j], xr[j], rhs1r);
            rhs1i = Math.fma(-t[r1][j], xi[j], rhs1i);
        }

        // M = [[m11, m12], [m21, m22]] = B - lambda*I, with partial pivoting on column 1.
        double m11r = t[r0][r0] - wr; double m11i = -wi;
        double m12r = t[r0][r1];      double m12i = 0.0;
        double m21r = t[r1][r0];      double m21i = 0.0;
        double m22r = t[r1][r1] - wr; double m22i = -wi;
        if (Math.abs(m21r) + Math.abs(m21i) > Math.abs(m11r) + Math.abs(m11i)) {
            double tr; double ti;
            tr = m11r; ti = m11i; m11r = m21r; m11i = m21i; m21r = tr; m21i = ti;
            tr = m12r; ti = m12i; m12r = m22r; m12i = m22i; m22r = tr; m22i = ti;
            tr = rhs0r; ti = rhs0i; rhs0r = rhs1r; rhs0i = rhs1i; rhs1r = tr; rhs1i = ti;
        }
        if (Math.abs(m11r) + Math.abs(m11i) < smin) { m11r = smin; m11i = 0.0; }
        double[] l = divide(m21r, m21i, m11r, m11i);
        double p2r = m22r - (l[0] * m12r - l[1] * m12i);
        double p2i = m22i - (l[0] * m12i + l[1] * m12r);
        if (Math.abs(p2r) + Math.abs(p2i) < smin) { p2r = smin; p2i = 0.0; }
        double e1r = rhs1r - (l[0] * rhs0r - l[1] * rhs0i);
        double e1i = rhs1i - (l[0] * rhs0i + l[1] * rhs0r);

        double smallestPivot = Math.min(Math.abs(m11r) + Math.abs(m11i), Math.abs(p2r) + Math.abs(p2i));
        double largestRhs = Math.max(Math.max(Math.abs(rhs0r) + Math.abs(rhs0i), Math.abs(e1r) + Math.abs(e1i)), 0.0);
        double factor = rescaleFactor(largestRhs, 0.0, smallestPivot);
        if (factor < 1.0) {
            scaleAll(xr, xi, top, factor);
            rhs0r *= factor; rhs0i *= factor; e1r *= factor; e1i *= factor;
        }

        double[] y1 = divide(e1r, e1i, p2r, p2i);
        double[] numerator = {rhs0r - (m12r * y1[0] - m12i * y1[1]), rhs0i - (m12r * y1[1] + m12i * y1[0])};
        double[] y0 = divide(numerator[0], numerator[1], m11r, m11i);
        xr[r0] = y0[0]; xi[r0] = y0[1];
        xr[r1] = y1[0]; xi[r1] = y1[1];
    }

    /**
     * Returns a factor in {@code (0, 1]} by which the right-hand side and
     * partial solution must be scaled so that {@code rhs/denominator} stays
     * below {@link #HUGE_QUOTIENT}.
     */
    private static double rescaleFactor(double rhsReal, double rhsImaginary, double denominatorMagnitude) {
        double rhsMagnitude = Math.abs(rhsReal) + Math.abs(rhsImaginary);
        double limit = denominatorMagnitude * HUGE_QUOTIENT;
        return rhsMagnitude > limit ? limit / rhsMagnitude : 1.0;
    }

    private static void scaleAll(double[] xr, double[] xi, int top, double factor) {
        for (int j = 0; j < top; j++) {
            xr[j] *= factor;
            xi[j] *= factor;
        }
    }

    /** Complex division by Smith's algorithm, which avoids overflow in the intermediate products. */
    private static double[] divide(double ar, double ai, double br, double bi) {
        if (Math.abs(br) >= Math.abs(bi)) {
            double ratio = bi / br;
            double denominator = br + bi * ratio;
            return new double[]{(ar + ai * ratio) / denominator, (ai - ar * ratio) / denominator};
        }
        double ratio = br / bi;
        double denominator = bi + br * ratio;
        return new double[]{(ar * ratio + ai) / denominator, (ai * ratio - ar) / denominator};
    }

    /** Scales to unit Euclidean norm and, for complex vectors, rotates so the largest component is real and positive. */
    private static void normalize(double[] re, double[] im, boolean complex) {
        StableNorm norm = new StableNorm();
        for (int i = 0; i < re.length; i++) {
            norm.add(re[i]);
            norm.add(im[i]);
        }
        double length = norm.value();
        if (!(length > 0.0) || !Double.isFinite(length))
            throw new ArithmeticException("eigenvector computation produced a zero or non-finite vector");
        for (int i = 0; i < re.length; i++) {
            re[i] /= length;
            im[i] /= length;
        }
        if (!complex) return;

        int largest = 0;
        double largestMagnitude = -1.0;
        for (int i = 0; i < re.length; i++) {
            double magnitude = Math.hypot(re[i], im[i]);
            if (magnitude > largestMagnitude) {
                largestMagnitude = magnitude;
                largest = i;
            }
        }
        // Multiply by conj(z_m)/|z_m| so z_m becomes |z_m|.
        double pr = re[largest] / largestMagnitude;
        double pi = -im[largest] / largestMagnitude;
        for (int i = 0; i < re.length; i++) {
            double nr = re[i] * pr - im[i] * pi;
            double ni = re[i] * pi + im[i] * pr;
            re[i] = nr;
            im[i] = ni;
        }
        re[largest] = largestMagnitude;
        im[largest] = 0.0;
    }
}
