package tech.kayys.aljabr.numerics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class CompensatedSumTest {

    @Test
    void retainsLowOrderTermsDuringCancellation() {
        CompensatedSum sum = new CompensatedSum();
        sum.add(1.0e16);
        sum.add(1.0);
        sum.add(-1.0e16);

        assertEquals(1.0, sum.value());
    }

    @Test
    void accumulatesProductsWithTheirRoundingResiduals() {
        CompensatedSum sum = new CompensatedSum();
        sum.addProduct(1.0e16, 1.0);
        sum.addProduct(1.0, 1.0);
        sum.addProduct(-1.0e16, 1.0);

        assertEquals(1.0, sum.value());
    }

    @Test
    void rejectsNonFiniteOperandsAndUnrepresentableProducts() {
        CompensatedSum sum = new CompensatedSum();
        assertThrows(IllegalArgumentException.class, () -> sum.add(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> sum.addProduct(Double.MAX_VALUE, 2.0));
    }

    @Test
    void rejectsOverflowingAdditionWithoutCorruptingAccumulator() {
        CompensatedSum sum = new CompensatedSum();
        sum.add(Double.MAX_VALUE);

        assertThrows(IllegalArgumentException.class, () -> sum.add(Double.MAX_VALUE));
        sum.add(-Double.MAX_VALUE);

        assertEquals(0.0, sum.value());
    }

    @Test
    void rejectsUnrepresentableFinalValue() {
        CompensatedSum sum = new CompensatedSum();
        sum.add(Double.MAX_VALUE);
        sum.add(-Double.MIN_VALUE);

        assertEquals(Double.MAX_VALUE, sum.value());
    }

    @Test
    void allowPolicyPropagatesNonFiniteValuesAndRetainsPrecision() {
        CompensatedSum cancellation = new CompensatedSum(NonFinitePolicy.ALLOW);
        cancellation.add(1.0e16);
        cancellation.add(1.0);
        cancellation.add(-1.0e16);
        assertEquals(1.0, cancellation.value());

        CompensatedSum nan = new CompensatedSum(NonFinitePolicy.ALLOW);
        nan.add(1.0);
        nan.add(Double.NaN);
        nan.add(2.0);
        assertEquals(Double.NaN, nan.value());

        CompensatedSum inf = new CompensatedSum(NonFinitePolicy.ALLOW);
        inf.add(Double.POSITIVE_INFINITY);
        assertEquals(Double.POSITIVE_INFINITY, inf.value());
        inf.add(Double.NEGATIVE_INFINITY);
        assertEquals(Double.NaN, inf.value());
    }
}
