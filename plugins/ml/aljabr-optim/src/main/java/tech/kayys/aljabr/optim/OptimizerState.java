package tech.kayys.aljabr.optim;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Internal tensor state shared by stateful optimizer implementations. */
final class OptimizerState {
    final Map<String, Tensor> firstMoment = new HashMap<>();
    final Map<String, Tensor> secondMoment = new HashMap<>();
    final Map<String, Tensor> maximumSecondMoment = new HashMap<>();
    final Map<String, Tensor> parameterSnapshots = new HashMap<>();
    final Map<String, Long> parameterSteps = new HashMap<>();

    void resetParameter(String name) {
        // Detach every owned tensor and clear all metadata before invoking
        // user/backend resource cleanup. A failing release must not leave
        // this parameter half-reset.
        List<Tensor> owned = new ArrayList<>(3);
        addIfPresent(owned, firstMoment.remove(name));
        addIfPresent(owned, secondMoment.remove(name));
        addIfPresent(owned, maximumSecondMoment.remove(name));
        parameterSnapshots.remove(name);
        parameterSteps.remove(name);
        releaseAll(owned);
    }

    void clear() {
        Set<String> names = new LinkedHashSet<>();
        names.addAll(firstMoment.keySet());
        names.addAll(secondMoment.keySet());
        names.addAll(maximumSecondMoment.keySet());
        names.addAll(parameterSnapshots.keySet());
        names.addAll(parameterSteps.keySet());

        Throwable failure = null;
        for (String name : names) {
            try {
                resetParameter(name);
            } catch (RuntimeException | Error cleanupFailure) {
                if (failure == null) {
                    failure = cleanupFailure;
                } else {
                    failure.addSuppressed(cleanupFailure);
                }
            }
        }
        rethrow(failure);
    }

    private static void addIfPresent(List<Tensor> tensors, Tensor tensor) {
        if (tensor != null) {
            tensors.add(tensor);
        }
    }

    static void releaseAll(Iterable<? extends Tensor> tensors, Throwable primaryFailure) {
        Throwable failure = primaryFailure;
        for (Tensor tensor : tensors) {
            try {
                tensor.release();
            } catch (RuntimeException | Error cleanupFailure) {
                if (failure == null) {
                    failure = cleanupFailure;
                } else if (failure != cleanupFailure) {
                    failure.addSuppressed(cleanupFailure);
                }
            }
        }
        if (primaryFailure == null) {
            rethrow(failure);
        }
    }

    private static void releaseAll(List<Tensor> tensors) {
        releaseAll(tensors, null);
    }

    private static void rethrow(Throwable failure) {
        if (failure instanceof RuntimeException runtimeFailure) {
            throw runtimeFailure;
        }
        if (failure instanceof Error errorFailure) {
            throw errorFailure;
        }
    }
}
