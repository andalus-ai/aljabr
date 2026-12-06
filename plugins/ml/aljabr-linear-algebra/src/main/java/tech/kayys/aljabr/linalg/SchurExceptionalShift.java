package tech.kayys.aljabr.linalg;

/**
 * Deterministic exceptional-shift policy for a stagnating real Schur block.
 *
 * <p>The shift is displaced from the trailing diagonal by three quarters
 * of the trailing subdiagonal magnitude. This perturbs a repeatedly reused
 * Rayleigh/Wilkinson-style shift while remaining local to the active block.</p>
 */
public final class SchurExceptionalShift {
    /** Number of consecutive non-contracting steps before an exceptional shift. */
    public static final int STAGNATION_LIMIT = 10;

    private SchurExceptionalShift() {
    }

    /**
     * Computes a finite exceptional real shift from the trailing 2x2 block.
     *
     * @param trailingDiagonal bottom-right diagonal entry
     * @param trailingSubdiagonal bottom-left entry of the trailing 2x2 block
     * @return displaced shift, or the diagonal entry if displacement overflows
     */
    public static double realShift(double trailingDiagonal, double trailingSubdiagonal) {
        if (!Double.isFinite(trailingDiagonal) || !Double.isFinite(trailingSubdiagonal)) {
            throw new IllegalArgumentException("exceptional-shift inputs must be finite");
        }
        double displacement = 0.75 * Math.abs(trailingSubdiagonal);
        double direction = Math.copySign(1.0, trailingDiagonal == 0.0 ? 1.0 : trailingDiagonal);
        double candidate = Math.fma(direction, displacement, trailingDiagonal);
        return Double.isFinite(candidate) ? candidate : trailingDiagonal;
    }
}
