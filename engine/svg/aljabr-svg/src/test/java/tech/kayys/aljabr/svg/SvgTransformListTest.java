package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class SvgTransformListTest {
    @Test
    void parsesEverySupportedTransformFunction() {
        var values = SvgTransformList.parse(
                "matrix(1, 0, 0, 1, 10, 20) translate(4) scale(2, .5) "
                        + "rotate(45, 10, 20) skewX(-12) skewY(3e1)");
        assertEquals(6, values.size());
        assertEquals(SvgTransform.Kind.MATRIX, values.get(0).kind());
        assertEquals(SvgTransform.Kind.TRANSLATE, values.get(1).kind());
        assertEquals(new BigDecimal("4"), values.get(1).arguments().getFirst());
        assertEquals(new BigDecimal(".5"), values.get(2).arguments().get(1));
        assertEquals(3, values.get(3).arguments().size());
        assertEquals(SvgTransform.Kind.SKEW_X, values.get(4).kind());
        assertEquals(new BigDecimal("3e1"), values.get(5).arguments().getFirst());
    }

    @Test
    void acceptsWhitespaceAndSignedAdjacentNumberSeparators() {
        var values = SvgTransformList.parse("translate(10 20) scale(1-2)");
        assertEquals(2, values.size());
        assertEquals(new BigDecimal("-2"), values.get(1).arguments().get(1));
    }

    @Test
    void preservesUnknownAndMalformedFunctionsAsUnresolved() {
        var values = SvgTransformList.parse("perspective(10) rotate(1, 2) matrix(1,2)");
        assertEquals(3, values.size());
        assertTrue(values.stream().noneMatch(SvgTransform::isResolved));
        assertEquals("perspective(10)", values.getFirst().source());
        assertEquals("rotate(1, 2)", values.get(1).source());
    }

    @Test
    void retainsTheExactFunctionSourceAndDoesNotEvaluateIt() {
        var value = SvgTransformList.parse("translate(1.25e2, -3.5)").getFirst();
        assertEquals("translate(1.25e2, -3.5)", value.source());
        assertEquals(new BigDecimal("1.25e2"), value.arguments().getFirst());
    }
}
