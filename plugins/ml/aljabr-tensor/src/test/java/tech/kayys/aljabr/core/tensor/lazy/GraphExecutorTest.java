package tech.kayys.aljabr.core.tensor.lazy;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;

import java.lang.reflect.Proxy;
import java.util.List;
import java.util.Map;
import java.util.EnumSet;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GraphExecutorTest {

    @Test
    void everyOperationHasAnExplicitVjpCapabilityDecision() {
        Set<OpType> supported = EnumSet.of(
                OpType.CONTIGUOUS,
                OpType.ADD, OpType.SUB, OpType.MUL, OpType.BLEND, OpType.WHERE, OpType.DIV,
                OpType.ADD_SCALAR, OpType.MUL_SCALAR, OpType.DIV_SCALAR,
                OpType.MATMUL,
                OpType.RESHAPE, OpType.SLICE, OpType.INDEX_SELECT, OpType.INDEX_ADD,
                OpType.CAT, OpType.FLATTEN, OpType.UNSQUEEZE, OpType.SQUEEZE, OpType.TRANSPOSE,
                OpType.MEAN, OpType.SUM, OpType.MAX,
                OpType.RELU, OpType.SILU, OpType.GELU, OpType.SIGMOID, OpType.SOFTPLUS, OpType.TANH, OpType.EXP, OpType.LOG, OpType.POW, OpType.SIGN, OpType.SQRT, OpType.ABS);
        Set<OpType> registered = EnumSet.noneOf(OpType.class);

        for (OpType operation : OpType.values()) {
            if (OperationBackwardFunctions.forOperation(operation) != null) {
                registered.add(operation);
            }
        }

        assertEquals(supported, registered,
                "Update the VJP capability matrix whenever an operation gains or loses a rule");
    }

    @Test
    void maxVjpReceivesGraphOwnedWinningIndex() {
        Shape shape = new Shape(1);
        Tensor leaf = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "dtype" -> DType.F32;
                    case "requiresGrad" -> true;
                    case "toString" -> "DifferentiableMaxInput";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        GraphNode root = new GraphNode(
                OpType.MAX,
                List.of(GraphNode.constant(leaf)),
                new Object[0],
                shape,
                DType.F32,
                (forward, outputGradient, inputs, arguments) -> {
                    assertEquals(1, arguments.length);
                    assertEquals(2L, arguments[0],
                            "MAX VJP must receive the saved winning index, not the node's empty forward args");
                    return new Tensor[] { null };
                });
        root.setMaxReductionIndex(2L);
        root.setMaterializedData(tensor(new AtomicInteger()));

        AtomicInteger seedReleases = new AtomicInteger();
        Tensor seed = tensorWithScalarAdd(shape, seedReleases);

        new GraphExecutor(null).backward(root, seed);

        assertEquals(1, seedReleases.get(),
                "the executor-owned seed copy must be released after the VJP");
    }

    @Test
    void reluVjpUsesOutputSignAsMaskAndReleasesTheTemporaryMask() {
        AtomicInteger maskReleases = new AtomicInteger();
        Tensor mask = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "release" -> {
                        maskReleases.incrementAndGet();
                        yield null;
                    }
                    case "toString" -> "ReluActivationMask";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        Tensor output = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "sign" -> mask;
                    case "toString" -> "ReluOutput";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        Tensor result = tensor(new AtomicInteger());
        Tensor gradient = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "mul" -> {
                        assertSame(mask, args[0]);
                        yield result;
                    }
                    case "toString" -> "ReluOutputGradient";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        Tensor[] gradients = OperationBackwardFunctions.forOperation(OpType.RELU)
                .apply(output, gradient, List.of(gradient), new Object[0]);

        assertEquals(1, gradients.length);
        assertSame(result, gradients[0]);
        assertEquals(1, maskReleases.get(), "the temporary activation mask must be released");
    }

    @Test
    void absVjpUsesInputSignAndReleasesTemporarySignTensor() {
        AtomicInteger signReleases = new AtomicInteger();
        Tensor sign = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "release" -> {
                        signReleases.incrementAndGet();
                        yield null;
                    }
                    case "toString" -> "AbsSignTensor";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        Tensor input = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "sign" -> sign;
                    case "toString" -> "AbsInput";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        Tensor result = tensor(new AtomicInteger());
        Tensor gradient = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "mul" -> {
                        assertSame(sign, args[0]);
                        yield result;
                    }
                    case "toString" -> "AbsUpstreamGradient";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        Tensor[] gradients = OperationBackwardFunctions.forOperation(OpType.ABS)
                .apply(tensor(new AtomicInteger()), gradient, List.of(input), new Object[0]);

        assertEquals(1, gradients.length);
        assertSame(result, gradients[0]);
        assertEquals(1, signReleases.get(), "the temporary sign tensor must be released");
    }

    @Test
    void siluVjpUsesAnalyticalDerivativeAndReleasesTemporaryTensors() {
        AtomicInteger releases = new AtomicInteger();
        Tensor result = tensor(new AtomicInteger());
        Tensor derivative = tensorProxy(Map.of(), releases);
        Tensor outputTerm = tensorProxy(Map.of("add", derivative), releases);
        Tensor complement = tensorProxy(Map.of(), releases);
        Tensor ones = tensorProxy(Map.of("sub", complement), releases);
        Tensor zeroBase = tensorProxy(Map.of("add", ones), releases);
        Tensor sigmoid = tensorProxy(Map.of("zerosLike", zeroBase), releases);
        Tensor input = tensorProxy(Map.of("sigmoid", sigmoid), releases);
        Tensor output = tensorProxy(Map.of("mul", outputTerm), releases);
        Tensor gradient = tensorProxy(Map.of("mul", result), releases);

        Tensor[] gradients = OperationBackwardFunctions.forOperation(OpType.SILU)
                .apply(output, gradient, List.of(input), new Object[0]);

        assertEquals(1, gradients.length);
        assertSame(result, gradients[0]);
        assertEquals(6, releases.get(),
                "sigmoid, zero base, ones, complement and output term are temporary");
    }

    @Test
    void geluVjpUsesTanhApproximationAndReleasesEveryIntermediate() {
        AtomicInteger created = new AtomicInteger();
        AtomicInteger released = new AtomicInteger();
        Tensor input = arithmeticTensor(created, released);
        Tensor gradient = arithmeticTensor(created, released);

        Tensor[] gradients = OperationBackwardFunctions.forOperation(OpType.GELU)
                .apply(tensor(new AtomicInteger()), gradient, List.of(input), new Object[0]);

        assertEquals(1, gradients.length);
        assertEquals(created.get() - 1, released.get(),
                "all intermediate tensors must be released while the returned gradient remains owned");
        gradients[0].release();
        assertEquals(created.get(), released.get(),
                "the returned input gradient is independently caller-owned");
    }

    @Test
    void failedEvaluationReleasesOnlyOutputsCreatedByThatAttempt() {
        AtomicInteger leftReleases = new AtomicInteger();
        AtomicInteger rightReleases = new AtomicInteger();
        Tensor left = tensor(leftReleases);
        Tensor right = tensor(rightReleases);
        AtomicInteger intermediateReleases = new AtomicInteger();
        Tensor intermediate = tensor(intermediateReleases);
        AtomicInteger cachedReleases = new AtomicInteger();
        Tensor cached = tensor(cachedReleases);

        GraphNode add = new GraphNode(
                OpType.ADD, List.of(GraphNode.constant(left), GraphNode.constant(right)),
                new Object[0], new Shape(2, 2), DType.F32);
        GraphNode previouslyMaterialized = new GraphNode(
                OpType.RELU, List.of(GraphNode.constant(left)),
                new Object[0], new Shape(2, 2), DType.F32);
        previouslyMaterialized.setMaterializedData(cached);

        GraphNode root = new GraphNode(
                OpType.MATMUL, List.of(add, previouslyMaterialized),
                new Object[0], new Shape(2, 2), DType.F32);

        ComputeBackend backend = (ComputeBackend) Proxy.newProxyInstance(
                ComputeBackend.class.getClassLoader(),
                new Class<?>[] { ComputeBackend.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "add" -> intermediate;
                    case "matmul" -> throw new IllegalStateException("backend failure");
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        GraphExecutor executor = new GraphExecutor(backend);
        assertThrows(IllegalStateException.class, () -> executor.evaluate(root));

        assertFalse(add.isEvaluated(), "failed attempt must clear its intermediate node");
        assertFalse(root.isEvaluated(), "failed root must remain unevaluated");
        assertEquals(1, intermediateReleases.get(), "new intermediate must be released once");
        assertTrue(previouslyMaterialized.isEvaluated(), "pre-existing cached output must be preserved");
        assertSame(cached, previouslyMaterialized.getMaterializedData());
        assertEquals(0, cachedReleases.get(), "pre-existing cached output must not be released");
        assertEquals(0, leftReleases.get(), "caller-owned left leaf must not be released");
        assertEquals(0, rightReleases.get(), "caller-owned right leaf must not be released");
    }

    @Test
    void releaseAllAttemptsEveryTensorAndSuppressesLaterFailures() {
        AtomicInteger firstAttempts = new AtomicInteger();
        AtomicInteger secondAttempts = new AtomicInteger();
        AtomicInteger thirdAttempts = new AtomicInteger();
        IllegalStateException firstFailure = new IllegalStateException("first cleanup failure");
        IllegalArgumentException secondFailure = new IllegalArgumentException("second cleanup failure");

        Tensor first = releaseFailingTensor(firstAttempts, firstFailure);
        Tensor second = releaseFailingTensor(secondAttempts, secondFailure);
        Tensor third = releaseFailingTensor(thirdAttempts, null);

        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> GraphExecutor.releaseAll(first, second, third));

        assertSame(firstFailure, thrown);
        assertEquals(1, thrown.getSuppressed().length);
        assertSame(secondFailure, thrown.getSuppressed()[0]);
        assertEquals(1, firstAttempts.get());
        assertEquals(1, secondAttempts.get());
        assertEquals(1, thirdAttempts.get());
    }

    @Test
    void leafGradientIsReleasedWhenReplacingPreviousGradientFails() {
        Shape shape = new Shape(2, 2);
        AtomicInteger propagatedGradientReleases = new AtomicInteger();
        AtomicInteger accumulatedGradientReleases = new AtomicInteger();
        Tensor propagatedGradient = tensor(propagatedGradientReleases);
        Tensor accumulatedGradient = tensorWithAdd(shape, accumulatedGradientReleases);
        IllegalStateException replacementFailure = new IllegalStateException("previous gradient release failed");
        AtomicReference<Tensor> leafOwnedGradient = new AtomicReference<>();

        Tensor leaf = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "dtype" -> DType.F32;
                    case "device" -> DeviceType.CPU;
                    case "requiresGrad" -> true;
                    case "grad" -> leafOwnedGradient.get() != null ? leafOwnedGradient.get() : accumulatedGradient;
                    case "setGrad" -> {
                        leafOwnedGradient.set((Tensor) args[0]);
                        throw replacementFailure;
                    }
                    case "toString" -> "DifferentiableLeaf";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        AtomicInteger seedReleases = new AtomicInteger();
        Tensor seed = tensorWithScalarAdd(shape, seedReleases);
        AtomicInteger outputReleases = new AtomicInteger();
        Tensor output = tensor(outputReleases);
        GraphNode leafNode = GraphNode.constant(leaf);
        GraphNode root = new GraphNode(
                OpType.RELU,
                List.of(leafNode),
                new Object[0],
                shape,
                DType.F32,
                (forward, outputGradient, inputs, arguments) ->
                        new Tensor[] { propagatedGradient });
        root.setMaterializedData(output);

        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> new GraphExecutor(null).backward(root, seed));

        assertSame(replacementFailure, thrown);
        assertTrue(leafOwnedGradient.get() != null,
                "the replacement gradient remains leaf-owned after ownership transfer");
        assertEquals(1, propagatedGradientReleases.get(),
                "the executor-owned gradient must be released after setGrad fails");
        assertEquals(1, seedReleases.get(),
                "the output seed copy must be released after the backward failure");
        assertEquals(0, accumulatedGradientReleases.get(),
                "the replacement gradient remains leaf-owned after setGrad transfers ownership");
        assertEquals(0, outputReleases.get(), "materialized forward output remains caller/graph-owned");
    }


    @Test
    void backwardPreservesValidationFailureWhenGradientCleanupAlsoFails() {
        Shape outputShape = new Shape(2, 2);
        Shape invalidGradientShape = new Shape(1, 2);
        AtomicInteger contributionReleaseAttempts = new AtomicInteger();
        AtomicInteger seedCopyReleaseAttempts = new AtomicInteger();
        IllegalStateException contributionCleanupFailure =
                new IllegalStateException("contribution cleanup failed");
        IllegalArgumentException seedCleanupFailure =
                new IllegalArgumentException("seed cleanup failed");
        Tensor invalidContribution = releaseFailingTensor(
                invalidGradientShape, contributionReleaseAttempts, contributionCleanupFailure);
        Tensor seed = tensorWithScalarAdd(
                outputShape, seedCopyReleaseAttempts, seedCleanupFailure);
        Tensor leaf = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> outputShape;
                    case "dtype" -> DType.F32;
                    case "device" -> DeviceType.CPU;
                    case "requiresGrad" -> true;
                    case "toString" -> "DifferentiableLeaf";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
        Tensor output = tensor(new AtomicInteger());
        GraphNode root = new GraphNode(
                OpType.RELU,
                List.of(GraphNode.constant(leaf)),
                new Object[0],
                outputShape,
                DType.F32,
                (forward, outputGradient, inputs, arguments) ->
                        new Tensor[] { invalidContribution });
        root.setMaterializedData(output);

        IllegalArgumentException thrown = assertThrows(
                IllegalArgumentException.class,
                () -> new GraphExecutor(null).backward(root, seed));

        assertTrue(thrown.getMessage().contains("broadcasting gradients"));
        assertEquals(1, contributionReleaseAttempts.get(),
                "invalid VJP contribution must be released");
        assertEquals(1, seedCopyReleaseAttempts.get(),
                "executor-owned output seed copy must be released");
        assertEquals(1, thrown.getSuppressed().length,
                "cleanup failure must be suppressed onto the validation failure");
        assertSame(contributionCleanupFailure, thrown.getSuppressed()[0]);
        assertEquals(1, thrown.getSuppressed()[0].getSuppressed().length,
                "later cleanup failures must remain suppressed on the first cleanup failure");
        assertSame(seedCleanupFailure, thrown.getSuppressed()[0].getSuppressed()[0]);
    }


    @Test
    void backwardPreservesVjpFailureWhenRemainingGradientCleanupFails() {
        Shape shape = new Shape(2, 2);
        IllegalStateException backwardFailure = new IllegalStateException("right VJP failed");
        IllegalArgumentException rightGradientCleanup =
                new IllegalArgumentException("right gradient cleanup failed");
        IllegalStateException leftGradientCleanup =
                new IllegalStateException("pending gradient cleanup failed");
        AtomicInteger rightGradientReleases = new AtomicInteger();
        AtomicInteger leftGradientReleases = new AtomicInteger();
        Tensor leftContribution = releaseFailingTensor(
                shape, leftGradientReleases, leftGradientCleanup);
        Tensor rightContribution = releaseFailingTensor(
                shape, rightGradientReleases, rightGradientCleanup);

        Tensor leftLeaf = differentiableLeaf(shape);
        Tensor rightLeaf = differentiableLeaf(shape);
        GraphNode left = new GraphNode(
                OpType.RELU, List.of(GraphNode.constant(leftLeaf)), new Object[0], shape, DType.F32,
                (forward, outputGradient, inputs, arguments) -> new Tensor[1]);
        GraphNode right = new GraphNode(
                OpType.RELU, List.of(GraphNode.constant(rightLeaf)), new Object[0], shape, DType.F32,
                (forward, outputGradient, inputs, arguments) -> {
                    throw backwardFailure;
                });
        left.setMaterializedData(tensor(new AtomicInteger()));
        right.setMaterializedData(tensor(new AtomicInteger()));
        GraphNode root = new GraphNode(
                OpType.ADD, List.of(left, right), new Object[0], shape, DType.F32,
                (forward, outputGradient, inputs, arguments) ->
                        new Tensor[] { leftContribution, rightContribution });
        root.setMaterializedData(tensor(new AtomicInteger()));

        Tensor seed = tensorWithScalarAdd(shape, new AtomicInteger());
        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> new GraphExecutor(null).backward(root, seed));

        assertSame(backwardFailure, thrown);
        assertEquals(1, rightGradientReleases.get(),
                "the gradient whose VJP failed must still be released");
        assertEquals(1, leftGradientReleases.get(),
                "the remaining accumulated gradient must be released in the outer cleanup");
        assertEquals(2, thrown.getSuppressed().length,
                "both node-local and remaining-gradient cleanup failures must be suppressed");
        assertSame(rightGradientCleanup, thrown.getSuppressed()[0]);
        assertSame(leftGradientCleanup, thrown.getSuppressed()[1]);
    }

    @Test
    void failedBackwardDoesNotPublishEarlierLeafContributions() {
        Shape shape = new Shape(2, 2);
        AtomicInteger leafPublications = new AtomicInteger();
        Tensor priorGradient = tensor(new AtomicInteger());
        AtomicReference<Tensor> publishedGradient = new AtomicReference<>(priorGradient);
        Tensor leaf = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "dtype" -> DType.F32;
                    case "device" -> DeviceType.CPU;
                    case "requiresGrad" -> true;
                    case "grad" -> publishedGradient.get();
                    case "setGrad" -> {
                        leafPublications.incrementAndGet();
                        publishedGradient.set((Tensor) args[0]);
                        yield null;
                    }
                    case "toString" -> "TransactionalLeaf";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        Tensor failingLeaf = differentiableLeaf(shape);
        GraphNode validLeafNode = GraphNode.constant(leaf);
        GraphNode failingBranch = new GraphNode(
                OpType.RELU, List.of(GraphNode.constant(failingLeaf)),
                new Object[0], shape, DType.F32);
        GraphNode validBranch = new GraphNode(
                OpType.RELU, List.of(validLeafNode),
                new Object[0], shape, DType.F32,
                (forward, outputGradient, inputs, arguments) ->
                        new Tensor[] { tensor(new AtomicInteger()) });
        failingBranch.setMaterializedData(tensor(new AtomicInteger()));
        validBranch.setMaterializedData(tensor(new AtomicInteger()));

        GraphNode root = new GraphNode(
                OpType.ADD, List.of(failingBranch, validBranch),
                new Object[0], shape, DType.F32,
                (forward, outputGradient, inputs, arguments) ->
                        new Tensor[] {
                                tensor(new AtomicInteger()),
                                tensor(new AtomicInteger())
                        });
        root.setMaterializedData(tensor(new AtomicInteger()));

        assertThrows(
                UnsupportedOperationException.class,
                () -> new GraphExecutor(null).backward(
                        root, tensorWithScalarAdd(shape, new AtomicInteger())));

        assertEquals(0, leafPublications.get(),
                "a leaf reached before a later VJP failure must not receive a partial gradient");
        assertSame(priorGradient, publishedGradient.get(),
                "a failed backward pass must preserve the leaf's previously published gradient");
    }

    @Test
    void catVjpPreservesSliceFailureAndReleasesEveryEarlierGradient() {
        Shape inputShape = new Shape(1);
        Shape outputShape = new Shape(3);
        AtomicInteger firstReleaseAttempts = new AtomicInteger();
        AtomicInteger secondReleaseAttempts = new AtomicInteger();
        IllegalStateException sliceFailure = new IllegalStateException("third CAT slice failed");
        IllegalArgumentException cleanupFailure = new IllegalArgumentException("first gradient cleanup failed");
        Tensor firstGradient = releaseFailingTensor(inputShape, firstReleaseAttempts, cleanupFailure);
        Tensor secondGradient = releaseFailingTensor(inputShape, secondReleaseAttempts, null);
        AtomicInteger sliceCalls = new AtomicInteger();
        Tensor outputGradient = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> outputShape;
                    case "slice" -> switch (sliceCalls.getAndIncrement()) {
                        case 0 -> firstGradient;
                        case 1 -> secondGradient;
                        default -> throw sliceFailure;
                    };
                    case "toString" -> "CatOutputGradient";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });

        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> OperationBackwardFunctions.forOperation(OpType.CAT).apply(
                        tensor(new AtomicInteger()),
                        outputGradient,
                        List.of(
                                differentiableLeaf(inputShape),
                                differentiableLeaf(inputShape),
                                differentiableLeaf(inputShape)),
                        new Object[] { 0 }));

        assertSame(sliceFailure, thrown, "the VJP failure must remain primary");
        assertEquals(1, thrown.getSuppressed().length);
        assertSame(cleanupFailure, thrown.getSuppressed()[0]);
        assertEquals(1, firstReleaseAttempts.get(), "first partial gradient must be released");
        assertEquals(1, secondReleaseAttempts.get(),
                "later partial gradients must still be released after an earlier cleanup failure");
    }

    private static Tensor differentiableLeaf(Shape shape) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "dtype" -> DType.F32;
                    case "device" -> DeviceType.CPU;
                    case "requiresGrad" -> true;
                    case "toString" -> "DifferentiableLeaf";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor tensorWithScalarAdd(Shape shape, AtomicInteger releases) {
        return tensorWithScalarAdd(shape, releases, null);
    }

    private static Tensor tensorWithScalarAdd(
            Shape shape, AtomicInteger releaseAttempts, RuntimeException releaseFailure) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "add" -> releaseFailure == null
                            ? tensor(releaseAttempts)
                            : releaseFailingTensor(shape, releaseAttempts, releaseFailure);
                    case "release" -> {
                        releaseAttempts.incrementAndGet();
                        if (releaseFailure != null) {
                            throw releaseFailure;
                        }
                        yield null;
                    }
                    case "toString" -> "SeedTensor";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor tensorWithAdd(Shape shape, AtomicInteger resultReleases) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "add" -> tensor(resultReleases);
                    case "release" -> null;
                    case "toString" -> "PreviousGradient";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor releaseFailingTensor(
            AtomicInteger attempts, RuntimeException failure) {
        return releaseFailingTensor(new Shape(2, 2), attempts, failure);
    }

    private static Tensor releaseFailingTensor(
            Shape shape, AtomicInteger attempts, RuntimeException failure) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("shape")) {
                        return shape;
                    }
                    if (method.getName().equals("release")) {
                        attempts.incrementAndGet();
                        if (failure != null) {
                            throw failure;
                        }
                        return null;
                    }
                    if (method.getName().equals("toString")) {
                        return "ReleaseFailingTensor";
                    }
                    if (method.getName().equals("hashCode")) {
                        return System.identityHashCode(proxy);
                    }
                    if (method.getName().equals("equals")) {
                        return proxy == args[0];
                    }
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor tensorProxy(Map<String, Tensor> operations, AtomicInteger releases) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("release")) {
                        releases.incrementAndGet();
                        return null;
                    }
                    if (method.getName().equals("toString")) return "SiLUTrackingTensor";
                    if (method.getName().equals("hashCode")) return System.identityHashCode(proxy);
                    if (method.getName().equals("equals")) return proxy == args[0];
                    Tensor result = operations.get(method.getName());
                    if (result != null) return result;
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor arithmeticTensor(AtomicInteger created, AtomicInteger released) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("release")) {
                        released.incrementAndGet();
                        return null;
                    }
                    if (method.getName().equals("toString")) return "GeluTrackingTensor";
                    if (method.getName().equals("hashCode")) return System.identityHashCode(proxy);
                    if (method.getName().equals("equals")) return proxy == args[0];
                    if (Tensor.class.isAssignableFrom(method.getReturnType())) {
                        created.incrementAndGet();
                        return arithmeticTensor(created, released);
                    }
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    private static Tensor tensor(AtomicInteger releases) {
        Shape shape = new Shape(2, 2);
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "shape" -> shape;
                    case "dtype" -> DType.F32;
                    case "device" -> DeviceType.CPU;
                    case "requiresGrad" -> false;
                    case "release" -> {
                        releases.incrementAndGet();
                        yield null;
                    }
                    case "toString" -> "TrackingTensor";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }

}
