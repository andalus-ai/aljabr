package tech.kayys.aljabr.dataframe;

/** Small compensated accumulator used by eager FLOAT64 aggregations. */
final class CompensatedSum {
    private double sum;
    private double compensation;

    void add(double value) {
        if (!Double.isFinite(value) || !Double.isFinite(sum)) {
            sum += value;
            compensation = 0.0;
            return;
        }
        double next = sum + value;
        if (Math.abs(sum) >= Math.abs(value)) compensation += (sum - next) + value;
        else compensation += (value - next) + sum;
        sum = next;
    }

    double value() {
        return sum + compensation;
    }
}
