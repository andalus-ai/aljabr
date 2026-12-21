package tech.kayys.aljabr.dataframe;

import java.math.BigDecimal;
import java.util.Objects;

/** Shared value semantics for numeric equality across DataFrame operations. */
final class ValueSemantics {
    private ValueSemantics() {}

    /** Canonicalizes values used in hash-based keys without changing stored column values. */
    static Object keyValue(Object value) {
        return value instanceof BigDecimal decimal ? decimal.stripTrailingZeros() : value;
    }

    /** Uses numeric equality for DECIMAL values and ordinary equality for other types. */
    static boolean equal(Object left, Object right) {
        if (left instanceof BigDecimal a && right instanceof BigDecimal b)
            return a.compareTo(b) == 0;
        return Objects.equals(left, right);
    }
}
