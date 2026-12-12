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
}
