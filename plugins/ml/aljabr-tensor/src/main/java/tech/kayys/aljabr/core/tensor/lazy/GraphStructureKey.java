package tech.kayys.aljabr.core.tensor.lazy;

import java.lang.reflect.Array;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Optional;

import tech.kayys.aljabr.core.tensor.DType;

/**
 * Immutable, backend-independent description of a graph's forward structure.
 *
 * <p>The key captures operation order, input-edge identity (including shared
 * subgraphs), output shapes and dtypes, and supported immutable operation
 * arguments. Constant tensor contents and all runtime materialization state are
 * deliberately excluded: immutable execution plans may be reused for different
 * graph instances and runtime values with the same structure.</p>
 *
 * <p>Unsupported argument types produce no key rather than falling back to
 * identity, mutable hash codes, or unstable string representations. The key is
 * consumed by immutable execution-plan compilation and bounded in-memory plan
 * caches; backend constraints and runtime tensor state remain separate.</p>
 */
public record GraphStructureKey(List<Node> nodes, int rootId) {

    public GraphStructureKey {
        nodes = List.copyOf(nodes);
        if (rootId < 0 || rootId >= nodes.size()) {
            throw new IllegalArgumentException("rootId must identify a node in the graph");
        }
    }

    /** One node in deterministic breadth-first discovery order. */
    public record Node(
            int id,
            OpType operation,
            List<Long> outputShape,
            DType outputDType,
            List<Integer> inputIds,
            List<Argument> arguments) {
        public Node {
            outputShape = List.copyOf(outputShape);
            inputIds = List.copyOf(inputIds);
            arguments = List.copyOf(arguments);
        }
    }

    /**
     * A canonical immutable representation of one supported operation argument.
     *
     * <p>The constructor is public because the record is part of the key's
     * inspectable value model. It therefore enforces the same immutable-value
     * restriction as the graph-key factory instead of allowing callers to
     * construct keys containing mutable objects.</p>
     */
    public record Argument(String type, Object value) {
        public Argument {
            if (type == null || type.isBlank()) {
                throw new IllegalArgumentException("Argument type must not be blank");
            }
            if (value instanceof List<?> elements) {
                List<Argument> snapshot = new ArrayList<>(elements.size());
                for (Object element : elements) {
                    if (!(element instanceof Argument argument)) {
                        throw new IllegalArgumentException(
                                "Canonical argument lists may contain only Argument values");
                    }
                    snapshot.add(argument);
                }
                value = List.copyOf(snapshot);
            } else if (value != null && !(value instanceof String)
                    && !(value instanceof Boolean) && !(value instanceof Byte)
                    && !(value instanceof Short) && !(value instanceof Integer)
                    && !(value instanceof Long)) {
                throw new IllegalArgumentException(
                        "Argument values must use immutable canonical scalar or list representations");
            }
        }
    }

    /**
     * Builds a structural key, or returns empty if an argument has no stable
     * value representation. Constant tensor payloads are never inspected.
     */
    public static Optional<GraphStructureKey> from(GraphNode root) {
        if (root == null) {
            return Optional.empty();
        }

        IdentityHashMap<GraphNode, Integer> ids = new IdentityHashMap<>();
        List<GraphNode> ordered = new ArrayList<>();
        ArrayDeque<GraphNode> pending = new ArrayDeque<>();
        ids.put(root, 0);
        ordered.add(root);
        pending.add(root);

        while (!pending.isEmpty()) {
            GraphNode current = pending.remove();
            for (GraphNode input : current.getInputs()) {
                if (!ids.containsKey(input)) {
                    ids.put(input, ordered.size());
                    ordered.add(input);
                    pending.add(input);
                }
            }
        }

        List<Node> descriptors = new ArrayList<>(ordered.size());
        for (int id = 0; id < ordered.size(); id++) {
            GraphNode current = ordered.get(id);
            List<Argument> arguments = new ArrayList<>();
            for (Object value : current.getArgs()) {
                Optional<Argument> canonical = canonicalArgument(value);
                if (canonical.isEmpty()) {
                    return Optional.empty();
                }
                arguments.add(canonical.get());
            }

            List<Long> dimensions = new ArrayList<>();
            for (long dimension : current.getOutputShape().dims()) {
                dimensions.add(dimension);
            }
            List<Integer> inputIds = current.getInputs().stream().map(ids::get).toList();
            descriptors.add(new Node(id, current.getOp(), dimensions,
                    current.getOutputDType(), inputIds, arguments));
        }

        return Optional.of(new GraphStructureKey(descriptors, 0));
    }

    private static Optional<Argument> canonicalArgument(Object value) {
        if (value == null) {
            return Optional.of(new Argument("null", null));
        }
        if (value instanceof String string) {
            return Optional.of(new Argument(String.class.getName(), string));
        }
        if (value instanceof Boolean bool) {
            return Optional.of(new Argument(Boolean.class.getName(), bool));
        }
        if (value instanceof Character character) {
            return Optional.of(new Argument(Character.class.getName(), (int) character));
        }
        if (value instanceof Byte || value instanceof Short
                || value instanceof Integer || value instanceof Long) {
            return Optional.of(new Argument(value.getClass().getName(), value));
        }
        if (value instanceof Float number) {
            return Optional.of(new Argument(Float.class.getName(), Float.floatToRawIntBits(number)));
        }
        if (value instanceof Double number) {
            return Optional.of(new Argument(Double.class.getName(), Double.doubleToRawLongBits(number)));
        }
        if (value instanceof Enum<?> enumeration) {
            return Optional.of(new Argument(enumeration.getDeclaringClass().getName(),
                    enumeration.name()));
        }
        if (value.getClass().isArray()) {
            int length = Array.getLength(value);
            List<Argument> elements = new ArrayList<>(length);
            for (int index = 0; index < length; index++) {
                Optional<Argument> element = canonicalArgument(Array.get(value, index));
                if (element.isEmpty()) {
                    return Optional.empty();
                }
                elements.add(element.get());
            }
            return Optional.of(new Argument(value.getClass().getName(),
                    Collections.unmodifiableList(elements)));
        }
        return Optional.empty();
    }
}
