package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class SvgTimeValueTest {

    @Test
    void parsesSvgUnitAndClockValues() {
        assertEquals(new BigDecimal("2.5"), SvgTimeValue.parseSvg("2.5s").seconds());
        assertEquals(new BigDecimal("0.250"), SvgTimeValue.parseSvg("250ms").seconds());
        assertEquals(new BigDecimal("3723.5"), SvgTimeValue.parseSvg("1:02:03.5").seconds());
        assertEquals(new BigDecimal("123.25"), SvgTimeValue.parseSvg("2:03.25").seconds());
    }

    @Test
    void parsesSvgOffsetsAndIndefinite() {
        SvgTimeValue offset = SvgTimeValue.parseSvg("-250ms");
        assertEquals(SvgTimeValue.Kind.OFFSET, offset.kind());
        assertEquals(new BigDecimal("-0.250"), offset.seconds());
        assertEquals(SvgTimeValue.Kind.INDEFINITE, SvgTimeValue.parseSvg("indefinite").kind());
    }

    @Test
    void preservesEventAndSyncbaseExpressionsWithoutEvaluatingThem() {
        SvgTimeValue event = SvgTimeValue.parseSvg("button.click+250ms");
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, event.kind());
        assertEquals("button.click+250ms", event.source());
        assertFalse(event.isResolved());
    }

    @Test
    void parsesCssTimesUsingCssGrammar() {
        assertEquals(new BigDecimal("2"), SvgTimeValue.parseCss("2s").seconds());
        assertEquals(new BigDecimal("0.125"), SvgTimeValue.parseCss("125ms").seconds());
        assertEquals(BigDecimal.ZERO, SvgTimeValue.parseCss("0").seconds());
        assertEquals(new BigDecimal("-0.5"), SvgTimeValue.parseCss("-0.5s").seconds());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, SvgTimeValue.parseCss("1:02").kind());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, SvgTimeValue.parseCss("calc(1s + 2s)").kind());
        assertEquals(SvgTimeValue.Kind.UNRESOLVED_EXPRESSION, SvgTimeValue.parseCss("1").kind());
    }

    @Test
    void rejectsNullAndInconsistentResolvedState() {
        assertThrows(NullPointerException.class, () -> SvgTimeValue.parseSvg(null));
        assertThrows(IllegalArgumentException.class, () ->
                new SvgTimeValue(SvgTimeValue.Grammar.SVG, SvgTimeValue.Kind.CLOCK_VALUE, "1s", null));
    }
}
