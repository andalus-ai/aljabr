package tech.kayys.aljabr.core.nn;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Abstract base class for all neural network modules in Aljabr.
 * Manages parameters, buffers, and submodules.
 * @author bhangun
 */
public abstract class NNModule implements AutoCloseable {

    protected final Map<String, Tensor> parameters = new LinkedHashMap<>();
    private final Map<String, Parameter> parameterObjects = new LinkedHashMap<>();
    private final java.util.Set<Tensor> retiredStateTensors =
            Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    protected final Map<String, Tensor> buffers = new LinkedHashMap<>();
    protected final Map<String, NNModule> submodules = new LinkedHashMap<>();
    protected boolean training = true;
    private final ComputeBackend computeBackend;

    protected NNModule() {
        this(null);
    }

    /** Creates a module whose parameters and buffers are owned by the supplied backend. */
    protected NNModule(ComputeBackend computeBackend) {
        this.computeBackend = computeBackend;
    }

    /** Returns the explicitly configured backend, or {@code null} for legacy modules. */
    public final ComputeBackend computeBackend() {
        return computeBackend;
    }

    protected final Tensor randomNormal(long... shape) {
        return computeBackend == null ? TensorFactory.randn(shape) : TensorFactory.randn(computeBackend, shape);
    }

    protected final Tensor zeros(long... shape) {
        return computeBackend == null ? TensorFactory.zeros(shape) : TensorFactory.zeros(computeBackend, shape);
    }

    protected final Tensor ones(long... shape) {
        return computeBackend == null ? TensorFactory.ones(shape) : TensorFactory.ones(computeBackend, shape);
    }

    /** Creates tensor data on this module's backend, preserving legacy behavior for unconfigured modules. */
    @SuppressWarnings("removal")
    protected final Tensor tensorOf(float[] values, long... shape) {
        return computeBackend == null
                ? TensorFactory.of(values, shape)
                : TensorFactory.of(values, computeBackend, shape);
    }

    protected final void validateInputBackend(Tensor input) {
        Objects.requireNonNull(input, "input must not be null");
        if (computeBackend != null && input.backend() != computeBackend) {
            throw new IllegalArgumentException("Module backend mismatch: expected "
                    + computeBackend.getClass().getName() + " but input uses "
                    + input.backend().getClass().getName());
        }
    }

    protected void registerParameter(String name, Tensor param) {
        registerParameter(name, param, true);
    }

    /** Registers a parameter and explicitly controls whether it is trainable. */
    protected void registerParameter(String name, Tensor param, boolean requiresGrad) {
        Objects.requireNonNull(name, "Parameter name must not be null");
        Objects.requireNonNull(param, "Parameter must not be null");
        validateOwnedTensor(name, param);
        param.setRequiresGrad(requiresGrad);
        Parameter registered = parameterObjects.get(name);
        if (registered == null) {
            parameters.put(name, param);
            parameterObjects.put(name, new Parameter(name, param, replacement -> replaceRegisteredParameter(name, replacement)));
        } else {
            Tensor previous = parameters.put(name, param);
            if (previous != null && previous != param) {
                retiredStateTensors.add(previous);
            }
            registered.replaceTensor(param);
        }
    }

    public Map<String, Tensor> parameters() {
        return parameters;
    }

    protected void registerBuffer(String name, Tensor buffer) {
        Objects.requireNonNull(name, "Buffer name must not be null");
        Objects.requireNonNull(buffer, "Buffer must not be null");
        validateOwnedTensor(name, buffer);
        buffers.put(name, buffer);
    }

    private void validateOwnedTensor(String name, Tensor tensor) {
        if (computeBackend != null && tensor.backend() != computeBackend) {
            throw new IllegalArgumentException("Module state '" + name + "' uses a different compute backend");
        }
    }

    protected <T extends NNModule> T registerModule(String name, T module) {
        Objects.requireNonNull(name, "NNModule name must not be null");
        Objects.requireNonNull(module, "NNModule must not be null");
        validateSubmoduleBackend(name, module);
        submodules.put(name, module);
        return module;
    }

    private void validateSubmoduleBackend(String name, NNModule module) {
        if (computeBackend == null) {
            return;
        }
        if (module.computeBackend() != null && module.computeBackend() != computeBackend) {
            throw new IllegalArgumentException("Submodule '" + name + "' uses a different compute backend");
        }
        module.stateDict().forEach((stateName, tensor) -> {
            if (tensor.backend() != computeBackend) {
                throw new IllegalArgumentException("Submodule '" + name + "' state '" + stateName
                        + "' uses a different compute backend");
            }
        });
    }

    protected <T extends NNModule> T register(String name, T module) {
        return registerModule(name, module);
    }


    protected Tensor register(String name, Tensor param) {
        registerParameter(name, param);
        return param;
    }

    public abstract Tensor forward(Tensor input);

    public NNModule train(boolean mode) {
        this.training = mode;
        submodules.values().forEach(m -> m.train(mode));
        return this;
    }

    public NNModule train() {
        return train(true);
    }

    public NNModule eval() {
        return train(false);
    }

    public boolean isTraining() {
        return training;
    }

    public NNModule to(DeviceType device) {
        Objects.requireNonNull(device, "device must not be null");

        List<DeviceMigrationPlan> plans = new ArrayList<>();
        try {
            prepareDeviceMigration(device, plans,
                    Collections.newSetFromMap(new java.util.IdentityHashMap<>()));
        } catch (RuntimeException | Error failure) {
            releaseStagedTensors(plans, failure);
            throw failure;
        }

        // Preparation has completed for the entire module tree. Publication below
        // performs only in-memory ownership/map updates; no backend allocation occurs.
        for (DeviceMigrationPlan plan : plans) {
            plan.commit();
        }
        return this;
    }

    private void prepareDeviceMigration(
            DeviceType device,
            List<DeviceMigrationPlan> plans,
            java.util.Set<NNModule> visited) {
        if (!visited.add(this)) {
            return;
        }

        DeviceMigrationPlan plan = new DeviceMigrationPlan(this);
        plans.add(plan);

        for (Map.Entry<String, Tensor> entry : parameters.entrySet()) {
            Tensor previous = entry.getValue();
            Tensor moved = previous.to(device);
            if (moved != previous) {
                plan.stagedTensors.add(moved);
            }
            plan.movedParameters.put(entry.getKey(), moved);

            Tensor gradient = previous.grad();
            if (gradient != null && (moved != previous || gradient.device() != device)) {
                // A same-device parameter move may return the original tensor. Do
                // not attach a migrated gradient to that live tensor during prepare:
                // a later child failure must leave the original parameter untouched.
                if (moved == previous) {
                    moved = copyToDevice(previous, device);
                    moved.setRequiresGrad(previous.requiresGrad());
                    plan.movedParameters.put(entry.getKey(), moved);
                    plan.stagedTensors.add(moved);
                }

                Tensor movedGradient = copyToDevice(gradient, device);
                plan.movedGradients.put(entry.getKey(), movedGradient);
                plan.stagedTensors.add(movedGradient);
            }
        }

        for (Map.Entry<String, Tensor> entry : buffers.entrySet()) {
            Tensor previous = entry.getValue();
            Tensor moved = previous.to(device);
            plan.movedBuffers.put(entry.getKey(), moved);
            if (moved != previous) {
                plan.stagedTensors.add(moved);
            }
        }

        // setGrad transfers ownership only when it succeeds. Remove each gradient
        // from the staging list immediately after that transfer to avoid double release.
        for (Map.Entry<String, Tensor> entry : plan.movedGradients.entrySet()) {
            plan.movedParameters.get(entry.getKey()).setGrad(entry.getValue());
            plan.stagedTensors.remove(entry.getValue());
        }

        for (NNModule child : submodules.values()) {
            if (child != null) {
                child.prepareDeviceMigration(device, plans, visited);
            }
        }
    }

    private static void releaseStagedTensors(List<DeviceMigrationPlan> plans, Throwable primaryFailure) {
        for (DeviceMigrationPlan plan : plans) {
            for (Tensor tensor : plan.stagedTensors) {
                try {
                    tensor.release();
                } catch (RuntimeException | Error cleanupFailure) {
                    if (cleanupFailure != primaryFailure) {
                        primaryFailure.addSuppressed(cleanupFailure);
                    }
                }
            }
            plan.stagedTensors.clear();
        }
    }

    private static final class DeviceMigrationPlan {
        private final NNModule module;
        private final Map<String, Tensor> movedParameters = new LinkedHashMap<>();
        private final Map<String, Tensor> movedBuffers = new LinkedHashMap<>();
        private final Map<String, Tensor> movedGradients = new LinkedHashMap<>();
        private final List<Tensor> stagedTensors = new ArrayList<>();

        private DeviceMigrationPlan(NNModule module) {
            this.module = module;
        }

        private void commit() {
            movedParameters.forEach((name, moved) -> {
                Tensor previous = module.parameters.put(name, moved);
                Parameter registered = module.parameterObjects.get(name);
                if (registered != null && registered.tensor() != moved) {
                    registered.replaceTensor(moved);
                }
                if (previous != moved) {
                    module.retiredStateTensors.add(previous);
                }
            });
            movedBuffers.forEach((name, moved) -> {
                Tensor previous = module.buffers.put(name, moved);
                if (previous != moved) {
                    module.retiredStateTensors.add(previous);
                }
            });
            stagedTensors.clear();
        }
    }

    /**
     * Creates an independently owned gradient on the requested device.
     * When the source is already on that device, an explicit copy is needed:
     * sharing it would give two parameter tensors ownership of one gradient.
     */
    private static Tensor copyToDevice(Tensor source, DeviceType device) {
        if (source.device() != device) {
            Tensor moved = source.to(device);
            if (moved == source || moved.device() != device) {
                if (moved != source) {
                    moved.release();
                }
                throw new IllegalStateException("Backend did not transfer gradient to " + device);
            }
            return moved;
        }

        Tensor copy = source.zerosLike();
        try {
            source.backend().copyInto(copy, source);
            return copy;
        } catch (RuntimeException | Error failure) {
            copy.release();
            throw failure;
        }
    }

    /** Updates the module's live parameter map while retaining the previous value until close. */
    private void replaceRegisteredParameter(String name, Tensor replacement) {
        Tensor previous = parameters.get(name);
        if (previous != null && previous != replacement) {
            // Retain before publishing the replacement so a failed retention
            // cannot leave the module map ahead of its Parameter handle.
            retiredStateTensors.add(previous);
        }
        parameters.put(name, replacement);
    }

    /**
     * Clears gradients for this module and all registered submodules.
     *
     * <p>Gradient tensors are owned by their parameter tensors. Replacing a
     * gradient therefore releases the previous gradient after the zeroed
     * replacement has been installed.</p>
     */
    public void zeroGrad() {
        parameters.values().forEach(parameter -> {
            Tensor previousGradient = parameter.grad();
            if (previousGradient == null) {
                return;
            }
            Tensor zeroGradient = previousGradient.zerosLike();
            parameter.setGrad(zeroGradient);
        });
        submodules.values().forEach(NNModule::zeroGrad);
    }

    public List<Tensor> getParameters() {
        List<Tensor> all = new ArrayList<>(parameters.values());
        submodules.values().forEach(m -> all.addAll(m.getParameters()));
        return Collections.unmodifiableList(all);
    }

    public Map<String, Tensor> namedParameters() {
        Map<String, Tensor> result = new LinkedHashMap<>(parameters);
        submodules.forEach((name, module) -> module.namedParameters()
                .forEach((pName, param) -> result.put(name + "." + pName, param)));
        return Collections.unmodifiableMap(result);
    }

    /**
     * Returns registered parameter handles, including child modules, using
     * fully qualified names. The returned map is an immutable snapshot.
     *
     * <p>{@link #namedParameters()} remains available as the tensor-oriented
     * compatibility API.</p>
     */
    public Map<String, Parameter> namedParameterObjects() {
        Map<String, Parameter> result = new LinkedHashMap<>(parameterObjects);
        submodules.forEach((name, module) -> module.namedParameterObjects()
                .forEach((parameterName, parameter) ->
                        result.put(name + "." + parameterName, parameter)));
        return Collections.unmodifiableMap(result);
    }

    /** Returns unique parameter handles in module traversal order. */
    public List<Parameter> parameterObjects() {
        java.util.Set<Tensor> seen =
                Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        List<Parameter> result = new ArrayList<>();
        for (Parameter parameter : parameterObjects.values()) {
            if (seen.add(parameter.tensor())) {
                result.add(parameter);
            }
        }
        for (NNModule module : submodules.values()) {
            for (Parameter parameter : module.parameterObjects()) {
                if (seen.add(parameter.tensor())) {
                    result.add(parameter);
                }
            }
        }
        return Collections.unmodifiableList(result);
    }

    /** Returns parameters whose underlying tensors currently require gradients. */
    public List<Parameter> trainableParameterObjects() {
        return parameterObjects().stream().filter(Parameter::isTrainable).toList();
    }

    public Map<String, NNModule> children() {
        return Collections.unmodifiableMap(submodules);
    }

    public long parameterCount() {
        long count = 0;
        for (Tensor p : parameters.values()) {
            count += p.shape().numel();
        }
        for (NNModule m : submodules.values()) {
            count += m.parameterCount();
        }
        return count;
    }

    /**
     * Returns an immutable mapping of fully qualified parameter and buffer names to
     * their live tensors. The map is a snapshot; tensor values are not cloned.
     */
    public Map<String, Tensor> stateDict() {
        Map<String, Tensor> result = new LinkedHashMap<>(namedParameters());
        namedBuffers().forEach((name, tensor) -> {
            if (result.putIfAbsent(name, tensor) != null) {
                throw new IllegalStateException("Duplicate state name: " + name);
            }
        });
        return Collections.unmodifiableMap(result);
    }

    /** Returns fully qualified registered buffers, including child modules. */
    public Map<String, Tensor> namedBuffers() {
        Map<String, Tensor> result = new LinkedHashMap<>(buffers);
        submodules.forEach((name, module) -> module.namedBuffers()
                .forEach((bufferName, tensor) -> result.put(name + "." + bufferName, tensor)));
        return Collections.unmodifiableMap(result);
    }

    /**
     * Loads a complete state dictionary. Strict mode rejects missing and unexpected
     * names. All names, shapes, dtypes, and storage compatibility are checked before
     * any tensor is mutated.
     */
    public void loadStateDict(Map<String, Tensor> stateDict) {
        loadStateDict(stateDict, true);
    }

    /**
     * Loads matching tensors from a state dictionary.
     *
     * @param stateDict source tensors keyed by fully qualified state name
     * @param strict when true, source and destination state names must match exactly
     * @throws IllegalArgumentException if names, shapes, or dtypes are incompatible
     * @throws UnsupportedOperationException if the destination backend does not support the required storage transfer
     */
    public void loadStateDict(Map<String, Tensor> stateDict, boolean strict) {
        Objects.requireNonNull(stateDict, "stateDict must not be null");
        Map<String, Tensor> current = stateDict();
        Map<String, Tensor> supplied = new LinkedHashMap<>();
        stateDict.forEach((name, tensor) -> {
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("State names must not be null or blank");
            }
            supplied.put(name, Objects.requireNonNull(tensor, "State tensor must not be null: " + name));
        });

        if (strict) {
            List<String> missing = current.keySet().stream()
                    .filter(name -> !supplied.containsKey(name)).toList();
            List<String> unexpected = supplied.keySet().stream()
                    .filter(name -> !current.containsKey(name)).toList();
            if (!missing.isEmpty() || !unexpected.isEmpty()) {
                throw new IllegalArgumentException(
                        "State dictionary keys do not match; missing=" + missing + ", unexpected=" + unexpected);
            }
        }

        // Validate every matching entry before mutating any destination tensor.
        for (Map.Entry<String, Tensor> entry : supplied.entrySet()) {
            Tensor dst = current.get(entry.getKey());
            if (dst == null) {
                continue; // Only permitted in non-strict mode.
            }
            Tensor src = entry.getValue();
            if (!java.util.Arrays.equals(src.shape().dims(), dst.shape().dims())) {
                throw new IllegalArgumentException("Shape mismatch for state " + entry.getKey()
                        + ": expected " + dst.shape() + " but got " + src.shape());
            }
            if (src.dtype() != dst.dtype()) {
                throw new IllegalArgumentException("DType mismatch for state " + entry.getKey()
                        + ": expected " + dst.dtype() + " but got " + src.dtype());
            }
            dst.backend().validateCopyInto(dst, src);
        }

        for (Map.Entry<String, Tensor> entry : supplied.entrySet()) {
            Tensor dst = current.get(entry.getKey());
            if (dst == null) {
                continue;
            }
            dst.backend().copyInto(dst, entry.getValue());
        }
    }

    @Override
    public void close() {
        java.util.Set<Tensor> seenTensors =
                Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        List<Tensor> ownedTensors = new ArrayList<>();
        addOwnedTensors(parameters.values(), seenTensors, ownedTensors);
        addOwnedTensors(buffers.values(), seenTensors, ownedTensors);
        addOwnedTensors(retiredStateTensors, seenTensors, ownedTensors);

        java.util.Set<NNModule> seenModules =
                Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        List<Map.Entry<String, NNModule>> ownedModules = new ArrayList<>();
        for (Map.Entry<String, NNModule> entry : new LinkedHashMap<>(submodules).entrySet()) {
            NNModule module = entry.getValue();
            if (module != null && seenModules.add(module)) {
                ownedModules.add(Map.entry(entry.getKey(), module));
            }
        }

        // Detach state before invoking backend cleanup code. Failed resources
        // are re-attached below so a later close() can retry them. Tensor.release()
        // is required to be idempotent by the Tensor contract.
        parameters.clear();
        parameterObjects.clear();
        buffers.clear();
        retiredStateTensors.clear();
        submodules.clear();

        Throwable failure = null;
        for (Tensor tensor : ownedTensors) {
            try {
                tensor.release();
            } catch (RuntimeException | Error cleanupFailure) {
                retiredStateTensors.add(tensor);
                if (failure == null) {
                    failure = cleanupFailure;
                } else if (cleanupFailure != failure) {
                    failure.addSuppressed(cleanupFailure);
                }
            }
        }
        for (Map.Entry<String, NNModule> entry : ownedModules) {
            try {
                entry.getValue().close();
            } catch (RuntimeException | Error cleanupFailure) {
                submodules.put(entry.getKey(), entry.getValue());
                if (failure == null) {
                    failure = cleanupFailure;
                } else if (cleanupFailure != failure) {
                    failure.addSuppressed(cleanupFailure);
                }
            }
        }

        if (failure instanceof RuntimeException runtimeFailure) {
            throw runtimeFailure;
        }
        if (failure instanceof Error errorFailure) {
            throw errorFailure;
        }
    }

    private static void addOwnedTensors(
            Iterable<Tensor> candidates, java.util.Set<Tensor> seen, List<Tensor> owned) {
        for (Tensor tensor : candidates) {
            if (tensor != null && seen.add(tensor)) {
                owned.add(tensor);
            }
        }
    }

    @Override
    public String toString() {
        return getClass().getSimpleName() + "(training=" + training + ")";
    }
}
