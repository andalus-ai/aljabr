package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;

import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class SafetensorsTensorEncodingRegistryTest {

    @Test
    void everyAdvertisedSafetensorsScalarHasAWriterLayout() {
        for (String dtype : Set.of("BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2",
                "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL")) {
            var layout = SafetensorsTensorEncodingRegistry.find(dtype).orElseThrow();
            assertFalse(layout.dequantized(), dtype);
            assertEquals(dtype, layout.targetType());
            assertEquals(1, layout.elementsPerBlock());
        }
    }

    @Test
    void everyQuantizedLayoutHasBlockGeometryAndF32Output() {
        for (String dtype : Set.of("Q1_0", "MXFP4", "NVFP4", "TQ1_0", "TQ2_0",
                "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS",
                "IQ4_NL", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q4_0",
                "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0")) {
            var layout = SafetensorsTensorEncodingRegistry.find(dtype).orElseThrow();
            assertTrue(layout.dequantized(), dtype);
            assertEquals("F32", layout.targetType());
            assertTrue(layout.bytesPerBlock() > 0);
            assertTrue(layout.elementsPerBlock() > 0);
        }
    }

    @Test
    void nvfp4UsesCanonicalGgmlBlockGeometry() {
        var layout = SafetensorsTensorEncodingRegistry.find("nvfp4").orElseThrow();
        assertEquals(36, layout.bytesPerBlock());
        assertEquals(64, layout.elementsPerBlock());
    }

    @Test
    void unknownDtypesAreNotAdvertised() {
        assertTrue(SafetensorsTensorEncodingRegistry.find("NOT_A_DTYPE").isEmpty());
        assertFalse(SafetensorsTensorEncodingRegistry.supports("NOT_A_DTYPE"));
        assertFalse(SafetensorsTensorEncodingRegistry.isDequantized("NOT_A_DTYPE"));
    }
}
