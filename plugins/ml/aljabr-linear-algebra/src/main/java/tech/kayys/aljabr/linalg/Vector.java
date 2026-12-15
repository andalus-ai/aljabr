package tech.kayys.aljabr.linalg;

import java.util.Arrays;
import java.util.Objects;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NumericalChecks;
import tech.kayys.aljabr.numerics.StableNorm;

/** Immutable dense vector backed by a defensive copy of finite double-precision values. */
public final class Vector {
    private final double[] values;

    private Vector(double[] values) {
        this.values = values;
        for (int i = 0; i < values.length; i++) NumericalChecks.requireFinite(values[i], "vector[" + i + "]");
    }

    public static Vector of(double... values) {
        Objects.requireNonNull(values, "values");
        return new Vector(values.clone());
    }

    public int size() { return values.length; }
    public double get(int index) { return values[index]; }
    public double[] toArray() { return values.clone(); }

    public Vector add(Vector other) {
        requireSameSize(other);
        double[] result = new double[size()];
        for (int i = 0; i < size(); i++) result[i] = values[i] + other.values[i];
        return new Vector(result);
    }

    public Vector subtract(Vector other) {
        requireSameSize(other);
        double[] result = new double[size()];
        for (int i = 0; i < size(); i++) result[i] = values[i] - other.values[i];
        return new Vector(result);
    }

    public Vector scale(double scalar) {
        NumericalChecks.requireFinite(scalar, "scalar");
        double[] result = new double[size()];
        for (int i = 0; i < size(); i++) result[i] = values[i] * scalar;
        return new Vector(result);
    }

    public double dot(Vector other) {
        requireSameSize(other);
        CompensatedSum sum = new CompensatedSum();
        for (int i = 0; i < size(); i++) sum.addProduct(values[i], other.values[i]);
        return sum.value();
    }

    /** Sum of absolute values. Infinite if the sum overflows. */
    public double norm1() {
        double sum = 0.0;
        for (double value : values) sum += Math.abs(value);
        return sum;
    }

    /** Largest absolute value. */
    public double normInfinity() {
        double maximum = 0.0;
        for (double value : values) maximum = Math.max(maximum, Math.abs(value));
        return maximum;
    }

    public double norm2() {
        StableNorm norm = new StableNorm();
        for (double value : values) norm.add(value);
        return norm.value();
    }

    private void requireSameSize(Vector other) {
        Objects.requireNonNull(other, "other");
        if (size() != other.size()) throw new IllegalArgumentException("vector sizes differ: " + size() + " and " + other.size());
    }

    @Override public String toString() { return Arrays.toString(values); }
}
