package tech.kayys.aljabr.svg;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class SvgCssKeyframesTest {

    @Test
    void parsesFromToAndPercentageSelectorsWithoutEvaluatingValues() {
        String css = """
                @keyframes pulse {
                  from { opacity: 0; transform: translateX(0px); }
                  50%, 75% { opacity: .5; }
                  to { opacity: 1; }
                }
                """;

        SvgCssKeyframes rule = SvgCssKeyframes.parse(css).getFirst();
        assertEquals("pulse", rule.name());
        assertEquals(3, rule.frames().size());
        assertEquals("from", rule.frames().get(0).selector());
        assertEquals("50%, 75%", rule.frames().get(1).selector());
        assertEquals("to", rule.frames().get(2).selector());
        assertEquals("translateX(0px)", rule.frames().get(0).declarations().get(1).value());
        assertTrue(rule.source().startsWith("@keyframes pulse"));
    }

    @Test
    void supportsPrefixedRulesAndMultipleKeyframeBlocks() {
        String css = """
                @-webkit-keyframes fade { 0% { opacity: 0; } 100% { opacity: 1; } }
                @keyframes slide { from { transform: translateX(0); } to { transform: translateX(10px); } }
                """;

        var rules = SvgCssKeyframes.parse(css);
        assertEquals(2, rules.size());
        assertEquals("fade", rules.get(0).name());
        assertEquals("slide", rules.get(1).name());
    }

    @Test
    void preservesFunctionsAndQuotedSemicolonsInDeclarationValues() {
        String css = """
                @keyframes label { to { content: "a;b"; filter: drop-shadow(0 0 2px red); } }
                """;
        var declaration = SvgCssKeyframes.parse(css).getFirst().frames().getFirst().declarations();
        assertEquals("a;b", declaration.get(0).value().replace("\"", ""));
        assertEquals("drop-shadow(0 0 2px red)", declaration.get(1).value());
    }

    @Test
    void returnsNoRulesWhenKeyframesAreAbsentOrIncomplete() {
        assertTrue(SvgCssKeyframes.parse(".x { opacity: 1; }").isEmpty());
        assertTrue(SvgCssKeyframes.parse("@keyframes broken { from { opacity: 0; }").isEmpty());
    }
    @Test
    void exposesTypedFromToAndPercentageSelectors() {
        String css = "@keyframes pulse { from, 25%, 75% { opacity: 0; } to { opacity: 1; } }";
        var frames = SvgCssKeyframes.parse(css).getFirst().frames();

        var selectors = frames.getFirst().selectors();
        assertEquals(3, selectors.size());
        assertEquals(SvgCssKeyframeSelector.Kind.FROM, selectors.get(0).kind());
        assertEquals(new java.math.BigDecimal("25"), selectors.get(1).percentage());
        assertEquals(new java.math.BigDecimal("75"), selectors.get(2).percentage());
        assertEquals("from, 25%, 75%", frames.getFirst().selector());
        assertEquals(SvgCssKeyframeSelector.Kind.TO, frames.get(1).selectors().getFirst().kind());
    }

    @Test
    void preservesUnsupportedAndOutOfRangeSelectorsAsUnresolved() {
        String css = "@keyframes edge { -1% { opacity: 0; } 101% { opacity: 1; } weird { opacity: .5; } }";
        var frames = SvgCssKeyframes.parse(css).getFirst().frames();

        assertEquals(SvgCssKeyframeSelector.Kind.UNRESOLVED, frames.get(0).selectors().getFirst().kind());
        assertEquals("-1%", frames.get(0).selectors().getFirst().source());
        assertEquals(SvgCssKeyframeSelector.Kind.UNRESOLVED, frames.get(1).selectors().getFirst().kind());
        assertEquals(SvgCssKeyframeSelector.Kind.UNRESOLVED, frames.get(2).selectors().getFirst().kind());
    }

    @Test
    void parsesDecimalAndScientificPercentageSelectors() {
        assertEquals(new java.math.BigDecimal("12.5"),
                SvgCssKeyframeSelector.parse("12.5%").percentage());
        assertEquals(new java.math.BigDecimal("1E+2"),
                SvgCssKeyframeSelector.parse("1e2%").percentage());
    }


    @Test
    void handlesEscapedQuotesAndBackslashesInDeclarationValues() {
        String css = """
                @keyframes escaped {
                  to { content: "a\\\";b\\\\c"; opacity: 1; }
                }
                """;

        var declarations = SvgCssKeyframes.parse(css).getFirst().frames().getFirst().declarations();
        assertEquals(2, declarations.size());
        assertEquals("content", declarations.getFirst().property());
        assertEquals("opacity", declarations.getLast().property());
    }
}
