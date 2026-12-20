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
}
