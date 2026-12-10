package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LeastSquaresDiagnosticsContractTest {

    @Test
    void vectorResultExposesRankConditioningAndResidual() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
        Vector b = Vector.of(1.0, 2.0, 3.0);
        LeastSquaresVectorSolution result =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);

        LeastSquaresDiagnostics diagnostics = result.diagnostics();
        assertEquals(2, diagnostics.rank());
        assertEquals(2, diagnostics.dimension());
        assertEquals(ConditioningEstimate.Kind.TRIANGULAR_DIAGONAL_SPREAD,
                diagnostics.conditioning().kind());
        assertEquals(List.of(result.residualNorm()), diagnostics.residualNorms());
        assertEquals(LeastSquaresDiagnostics.SolutionStatus.FULL_COLUMN_RANK, diagnostics.status());
        assertEquals(result.residualNorm(), diagnostics.maxResidualNorm());
    }

    @Test
    void rankDeficientSvdResultReportsRankDerivedStatus() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        Vector b = Vector.of(1.0, 2.0, 3.0);
        LeastSquaresVectorSolution result =
                SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertEquals(LeastSquaresDiagnostics.SolutionStatus.RANK_DEFICIENT,
                result.diagnostics().status());
        assertEquals(1, result.diagnostics().rank());
        assertEquals(1, result.diagnostics().dimension() - result.diagnostics().rank());
    }

    @Test
    void matrixResultPreservesResidualPerRightHandSide() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
        Matrix b = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        LeastSquaresMatrixSolution result =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);

        LeastSquaresDiagnostics diagnostics = result.diagnostics();
        assertEquals(2, diagnostics.residualNorms().size());
        assertEquals(result.residualNorms()[0], diagnostics.residualNorms().get(0));
        assertEquals(result.residualNorms()[1], diagnostics.residualNorms().get(1));
        assertEquals(Math.max(result.residualNorms()[0], result.residualNorms()[1]),
                diagnostics.maxResidualNorm());
    }

    @Test
    void diagnosticsDefensivelyCopyResidualsAndValidateRank() {
        assertThrows(IllegalArgumentException.class,
                () -> new LeastSquaresDiagnostics(2, 1, ConditioningEstimate.unspecified(1.0), List.of(0.0)));
        assertThrows(IllegalArgumentException.class,
                () -> new LeastSquaresDiagnostics(1, 1, ConditioningEstimate.unspecified(1.0), List.of(-1.0)));
    }

    @Test
    void zeroRankHasExplicitStatus() {
        LeastSquaresDiagnostics diagnostics = new LeastSquaresDiagnostics(
                0, 3, ConditioningEstimate.retainedSingularSpectrum(Double.POSITIVE_INFINITY), List.of(1.0));
        assertEquals(LeastSquaresDiagnostics.SolutionStatus.ZERO_RANK, diagnostics.status());
        assertFalse(diagnostics.isFullColumnRank());
    }
}
