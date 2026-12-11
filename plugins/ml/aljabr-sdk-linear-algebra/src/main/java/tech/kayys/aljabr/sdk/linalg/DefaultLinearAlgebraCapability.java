package tech.kayys.aljabr.sdk.linalg;

import tech.kayys.aljabr.linalg.CholeskyDecomposition;
import tech.kayys.aljabr.linalg.EigenDecomposition;
import tech.kayys.aljabr.linalg.LDLTDecomposition;
import tech.kayys.aljabr.linalg.LUDecomposition;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.PivotedQRDecomposition;
import tech.kayys.aljabr.linalg.QRDecomposition;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.SymmetricEigenDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.Tolerance;

/** Default adapter delegating to the canonical linear-algebra module. */
public final class DefaultLinearAlgebraCapability implements LinearAlgebraCapability {
    @Override
    public Matrix matrix(double[][] values) {
        return Matrix.of(values);
    }

    @Override
    public Matrix identity(int size) {
        return Matrix.identity(size);
    }

    @Override
    public Vector vector(double... values) {
        return Vector.of(values);
    }

    @Override
    public QRDecomposition qr(Matrix matrix) {
        return QRDecomposition.factor(matrix);
    }

    @Override
    public QRDecomposition qr(Matrix matrix, Tolerance tolerance) {
        return QRDecomposition.factor(matrix, tolerance);
    }

    @Override
    public PivotedQRDecomposition pivotedQr(Matrix matrix) {
        return PivotedQRDecomposition.factor(matrix);
    }

    @Override
    public PivotedQRDecomposition pivotedQr(Matrix matrix, Tolerance tolerance) {
        return PivotedQRDecomposition.factor(matrix, tolerance);
    }

    @Override
    public LUDecomposition lu(Matrix matrix) {
        return LUDecomposition.factor(matrix);
    }

    @Override
    public LUDecomposition lu(Matrix matrix, Tolerance tolerance) {
        return LUDecomposition.factor(matrix, tolerance);
    }

    @Override
    public CholeskyDecomposition cholesky(Matrix matrix) {
        return CholeskyDecomposition.factor(matrix);
    }

    @Override
    public CholeskyDecomposition cholesky(Matrix matrix, Tolerance tolerance) {
        return CholeskyDecomposition.factor(matrix, tolerance);
    }

    @Override
    public LDLTDecomposition ldlt(Matrix matrix) {
        return LDLTDecomposition.factor(matrix);
    }

    @Override
    public LDLTDecomposition ldlt(Matrix matrix, Tolerance tolerance) {
        return LDLTDecomposition.factor(matrix, tolerance);
    }

    @Override
    public SingularValueDecomposition svd(Matrix matrix) {
        return SingularValueDecomposition.factor(matrix);
    }

    @Override
    public SingularValueDecomposition svd(Matrix matrix, Tolerance tolerance) {
        return SingularValueDecomposition.factor(matrix, tolerance);
    }

    @Override
    public SymmetricEigenDecomposition symmetricEigen(Matrix matrix) {
        return SymmetricEigenDecomposition.factor(matrix);
    }

    @Override
    public SymmetricEigenDecomposition symmetricEigen(Matrix matrix, Tolerance tolerance) {
        return SymmetricEigenDecomposition.factor(matrix, tolerance);
    }

    @Override
    public EigenDecomposition eigen(Matrix matrix) {
        return EigenDecomposition.factor(matrix);
    }
}
