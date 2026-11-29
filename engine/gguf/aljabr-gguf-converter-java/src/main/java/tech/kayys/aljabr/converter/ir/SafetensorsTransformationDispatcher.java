package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.TransformationStep;
import tech.kayys.aljabr.spi.model.ir.TransformationStrategy;
import tech.kayys.aljabr.spi.model.ir.TransformationStrategyRegistry;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Resolves GGUF-to-Safetensors plan operations before the writer creates output.
 *
 * <p>The dispatcher is deliberately metadata-only. Payload codecs and the
 * Safetensors writer remain owned by the conversion executor.
 */
final class SafetensorsTransformationDispatcher {

    private static final String SOURCE = "gguf";
    private static final String TARGET = "safetensors";

    private SafetensorsTransformationDispatcher() { }

    static AppliedPlan dispatch(ConversionPlan plan) throws IOException {
        Context context = new Context();
        new TransformationStrategyRegistry<Context>(List.of(new SafetensorsStrategy()))
                .execute(plan, context);
        return new AppliedPlan(context.steps);
    }

    record AppliedPlan(Map<String, TransformationStep> steps) {
        AppliedPlan {
            steps = Map.copyOf(steps);
        }

        boolean has(String path, TransformationStep.Action action) {
            if (steps.isEmpty()) {
                return true; // Preserve the legacy four-argument ConversionPlan behavior.
            }
            TransformationStep step = steps.get(path);
            return step != null && step.action() == action;
        }

        void require(String path, TransformationStep.Action action) throws IOException {
            if (!has(path, action)) {
                throw new IOException("AMIR plan is missing " + action + " for " + path);
            }
        }
    }

    private static final class Context {
        private final Map<String, TransformationStep> steps = new LinkedHashMap<>();

        void accept(TransformationStep step) throws IOException {
            if (steps.putIfAbsent(step.path(), step) != null) {
                throw new IOException("AMIR plan contains duplicate transformation path: " + step.path());
            }
        }
    }

    private static final class SafetensorsStrategy implements TransformationStrategy<Context> {
        @Override
        public String id() {
            return "gguf-safetensors-representation";
        }

        @Override
        public boolean supports(String source, String target, TransformationStep step) {
            if (!SOURCE.equalsIgnoreCase(source) || !TARGET.equalsIgnoreCase(target)) {
                return false;
            }
            String path = step.path();
            return switch (step.action()) {
                case PRESERVE -> path.endsWith("/payload");
                case DEQUANTIZE -> path.endsWith("/dataType");
                case REWRITE -> path.endsWith("/shape")
                        || path.startsWith("/metadata/")
                        || path.startsWith("/typedMetadata/")
                        || path.equals("/architectureDescriptor")
                        || path.equals("/graphs")
                        || path.equals("/assets")
                        || path.equals("/components")
                        || path.startsWith("/extensions/")
                        || path.startsWith("/tensors/");
                case OMIT -> path.startsWith("/metadata/")
                        || path.startsWith("/extensions/")
                        || path.startsWith("/tensors/");
                case CONVERT -> false;
            };
        }

        @Override
        public void execute(TransformationStep step, Context context) throws IOException {
            context.accept(step);
        }
    }
}
