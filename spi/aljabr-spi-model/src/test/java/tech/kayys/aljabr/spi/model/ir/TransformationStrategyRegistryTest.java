package tech.kayys.aljabr.spi.model.ir;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TransformationStrategyRegistryTest {

    private static final ModelIdentity IDENTITY = ModelIdentity.of("strategy-registry-test");

    @Test
    void dispatchesEachStepToItsUniqueStrategyInPlanOrder() throws Exception {
        var preserve = step("/tensors/a/payload", TransformationStep.Action.PRESERVE);
        var rewrite = step("/tensors/a/shape", TransformationStep.Action.REWRITE);
        List<String> executed = new ArrayList<>();
        var registry = new TransformationStrategyRegistry<String>(List.of(
                strategy("preserve", TransformationStep.Action.PRESERVE, executed),
                strategy("rewrite", TransformationStep.Action.REWRITE, executed)));

        registry.execute(plan(List.of(preserve, rewrite)), "context");

        assertEquals(List.of("preserve:/tensors/a/payload:context",
                "rewrite:/tensors/a/shape:context"), executed);
    }

    @Test
    void failsWhenAPlannedStepHasNoStrategy() {
        var registry = new TransformationStrategyRegistry<String>(List.of());

        IOException error = assertThrows(IOException.class,
                () -> registry.execute(plan(List.of(step("/extensions/vendor", TransformationStep.Action.OMIT))),
                        "context"));

        assertTrue(error.getMessage().contains("No transformation strategy"));
        assertTrue(error.getMessage().contains("/extensions/vendor"));
    }

    @Test
    void resolvesEntirePlanBeforeExecutingAnyStrategy() {
        List<String> executed = new ArrayList<>();
        var registry = new TransformationStrategyRegistry<String>(List.of(
                strategy("preserve", TransformationStep.Action.PRESERVE, executed)));
        var plan = plan(List.of(
                step("/tensors/a/payload", TransformationStep.Action.PRESERVE),
                step("/extensions/vendor", TransformationStep.Action.OMIT)));

        assertThrows(IOException.class, () -> registry.execute(plan, "context"));
        assertTrue(executed.isEmpty(), "no strategy should execute when plan coverage is incomplete");
    }

    @Test
    void failsWhenMoreThanOneStrategyClaimsTheSameStep() {
        var step = step("/tensors/a/payload", TransformationStep.Action.PRESERVE);
        var registry = new TransformationStrategyRegistry<String>(List.of(
                strategy("first", TransformationStep.Action.PRESERVE, new ArrayList<>()),
                strategy("second", TransformationStep.Action.PRESERVE, new ArrayList<>())));

        IOException error = assertThrows(IOException.class,
                () -> registry.execute(plan(List.of(step)), "context"));

        assertTrue(error.getMessage().contains("Ambiguous transformation strategies"));
    }

    @Test
    void rejectsDuplicateStrategyIdsIgnoringCase() {
        assertThrows(IllegalArgumentException.class, () -> new TransformationStrategyRegistry<String>(List.of(
                strategy("preserve", TransformationStep.Action.PRESERVE, new ArrayList<>()),
                strategy("PRESERVE", TransformationStep.Action.REWRITE, new ArrayList<>()))));
    }

    @Test
    void rejectsUnsupportedPlans() {
        var unsupported = new ConversionPlan(IDENTITY, "gguf", "safetensors",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.UNSUPPORTED, List.of()),
                List.of(step("/tensors/a/payload", TransformationStep.Action.PRESERVE)));
        var registry = new TransformationStrategyRegistry<String>(List.of());

        IOException error = assertThrows(IOException.class, () -> registry.execute(unsupported, "context"));

        assertTrue(error.getMessage().contains("UNSUPPORTED"));
    }

    @Test
    void acceptsLegacyPlansWithoutTransformationSteps() throws Exception {
        var legacy = new ConversionPlan(IDENTITY, "gguf", "safetensors",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of()));
        var registry = new TransformationStrategyRegistry<String>(List.of());

        assertDoesNotThrow(() -> registry.execute(legacy, "context"));
    }

    private static TransformationStrategy<String> strategy(
            String id, TransformationStep.Action action, List<String> executed) {
        return new TransformationStrategy<>() {
            @Override public String id() { return id; }
            @Override public boolean supports(String source, String target, TransformationStep step) {
                return "gguf".equals(source) && "safetensors".equals(target) && step.action() == action;
            }
            @Override public void execute(TransformationStep step, String context) {
                executed.add(id + ":" + step.path() + ":" + context);
            }
        };
    }

    private static TransformationStep step(String path, TransformationStep.Action action) {
        return new TransformationStep(path, action, "source", "target", "test");
    }

    private static ConversionPlan plan(List<TransformationStep> steps) {
        return new ConversionPlan(IDENTITY, "gguf", "safetensors",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.PARTIAL, List.of()), steps);
    }
}
