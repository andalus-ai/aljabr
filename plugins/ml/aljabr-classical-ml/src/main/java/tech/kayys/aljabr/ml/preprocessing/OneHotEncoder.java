package tech.kayys.aljabr.ml.preprocessing;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeSet;

import tech.kayys.aljabr.linalg.Matrix;

/**
 * Encodes categorical string values as binary one-hot feature rows with
 * deterministic sorted category ordering.
 */
public final class OneHotEncoder {
    public enum UnknownPolicy { ERROR, IGNORE }

    private final List<String> categories;
    private final Map<String, Integer> index;
    private final UnknownPolicy unknownPolicy;

    private OneHotEncoder(List<String> categories, UnknownPolicy unknownPolicy) {
        this.categories = List.copyOf(categories);
        this.index = new LinkedHashMap<>();
        for (int i = 0; i < this.categories.size(); i++) {
            this.index.put(this.categories.get(i), i);
        }
        this.unknownPolicy = unknownPolicy;
    }

    public static OneHotEncoder fit(String[] values) {
        return fit(values, UnknownPolicy.ERROR);
    }

    public static OneHotEncoder fit(String[] values, UnknownPolicy unknownPolicy) {
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(unknownPolicy, "unknownPolicy");
        if (values.length == 0) {
            throw new IllegalArgumentException("values must not be empty");
        }
        TreeSet<String> sorted = new TreeSet<>();
        for (int i = 0; i < values.length; i++) {
            if (values[i] == null) {
                throw new IllegalArgumentException("category value must not be null at index " + i);
            }
            sorted.add(values[i]);
        }
        return new OneHotEncoder(List.copyOf(sorted), unknownPolicy);
    }

    public Matrix transform(String[] values) {
        Objects.requireNonNull(values, "values");
        if (values.length == 0) {
            throw new IllegalArgumentException("values must not be empty");
        }
        int cols = categories.size();
        double[][] out = new double[values.length][cols];
        for (int row = 0; row < values.length; row++) {
            String value = values[row];
            Integer col = value == null ? null : index.get(value);
            if (col != null) {
                out[row][col] = 1.0;
            } else if (unknownPolicy == UnknownPolicy.ERROR) {
                throw new IllegalArgumentException("unknown category: " + value);
            }
        }
        return Matrix.of(out);
    }

    public List<String> categories() {
        return categories;
    }
}
