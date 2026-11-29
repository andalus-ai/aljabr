package tech.kayys.aljabr.spi.model.ir;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Immutable dispatcher for format-specific AMIR transformation strategies.
 *
 * <p>Every step in a non-legacy plan must resolve to exactly one strategy.
 * The complete plan is resolved before the first strategy is invoked, so a
 * missing or ambiguous handler cannot leave a partially executed plan.
 * The registry does not own payloads, writers, or I/O resources; those remain
 * in the adapter-provided context.
 *
 * @param <C> format-adapter execution context
 */
public final class TransformationStrategyRegistry<C> {

    private final List<TransformationStrategy<C>> strategies;

    public TransformationStrategyRegistry(List<? extends TransformationStrategy<C>> strategies) {
        Objects.requireNonNull(strategies, "strategies must not be null");
        Set<String> ids = new HashSet<>();
        for (TransformationStrategy<C> strategy : strategies) {
            Objects.requireNonNull(strategy, "strategy must not be null");
            String id = requireText(strategy.id(), "strategy id").toLowerCase(java.util.Locale.ROOT);
            if (!ids.add(id)) {
                throw new IllegalArgumentException("Duplicate transformation strategy id: " + strategy.id());
            }
        }
        this.strategies = List.copyOf(strategies);
    }

    /**
     * Executes transformations in plan order.
     *
     * <p>An empty transformation list is accepted for compatibility with
     * plans created through the legacy four-argument {@link ConversionPlan}
     * constructor. Such a plan intentionally performs no strategy dispatch.
     */
    public void execute(ConversionPlan plan, C context) throws IOException {
        Objects.requireNonNull(plan, "plan must not be null");
        Objects.requireNonNull(context, "context must not be null");
        if (!plan.isConvertible()) {
            throw new IOException("Cannot execute an UNSUPPORTED conversion plan");
        }

        List<TransformationStrategy<C>> resolved = new ArrayList<>(plan.transformations().size());
        for (TransformationStep step : plan.transformations()) {
            resolved.add(resolve(plan, step));
        }
        for (int i = 0; i < resolved.size(); i++) {
            resolved.get(i).execute(plan.transformations().get(i), context);
        }
    }

    private TransformationStrategy<C> resolve(ConversionPlan plan, TransformationStep step) throws IOException {
        TransformationStrategy<C> selected = null;
        for (TransformationStrategy<C> strategy : strategies) {
            if (!strategy.supports(plan.sourceFormat(), plan.targetFormat(), step)) {
                continue;
            }
            if (selected != null) {
                throw new IOException("Ambiguous transformation strategies for " + step.path()
                        + ": " + selected.id() + " and " + strategy.id());
            }
            selected = strategy;
        }
        if (selected == null) {
            throw new IOException("No transformation strategy for " + step.action()
                    + " at " + step.path() + " (" + plan.sourceFormat() + " -> "
                    + plan.targetFormat() + ")");
        }
        return selected;
    }

    private static String requireText(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value.trim();
    }
}
