package tech.kayys.aljabr.core.tensor.lazy;

import java.util.Objects;

/**
 * Conservative, backend-independent storage contract for a graph operation.
 *
 * <p>The contract records only guarantees shared by every conforming
 * {@code ComputeBackend}. It deliberately does not infer physical behavior
 * from operation names. In particular, reshape may preserve storage for
 * compatible layouts and materialize for others, so its output is marked
 * as potentially aliasing its input.</p>
 *
 * <p>{@link OpType#CONTIGUOUS} is the sole operation currently classified as
 * fresh: {@code ComputeBackend.contiguous} requires independently owned
 * storage that does not alias the input. All other operations remain
 * conservative until their SPI contract guarantees more.</p>
 */
public final class GraphOperationStorageContract {

    private static final GraphOperationStorageContract FRESH =
            new GraphOperationStorageContract(GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE);
    private static final GraphOperationStorageContract MAY_ALIAS =
            new GraphOperationStorageContract(GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT);
    private static final GraphOperationStorageContract UNKNOWN =
            new GraphOperationStorageContract(GraphValueStorageAnalysis.AliasKnowledge.UNKNOWN);

    private final GraphValueStorageAnalysis.AliasKnowledge aliasKnowledge;

    private GraphOperationStorageContract(GraphValueStorageAnalysis.AliasKnowledge aliasKnowledge) {
        this.aliasKnowledge = Objects.requireNonNull(aliasKnowledge, "aliasKnowledge");
    }

    /**
     * Returns the strongest storage guarantee that is valid independently
     * of the selected backend and runtime input layout.
     */
    public static GraphOperationStorageContract forOperation(OpType operation) {
        Objects.requireNonNull(operation, "operation");
        return switch (operation) {
            case CONTIGUOUS -> FRESH;
            // CPU reshape preserves storage for compatible layouts but may
            // materialize when the input layout cannot represent the result.
            case RESHAPE -> MAY_ALIAS;
            default -> UNKNOWN;
        };
    }

    public GraphValueStorageAnalysis.AliasKnowledge aliasKnowledge() {
        return aliasKnowledge;
    }

    /** Whether this operation guarantees a new, non-aliasing storage allocation. */
    public boolean guaranteesFreshStorage() {
        return aliasKnowledge == GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE;
    }

    /** Whether this operation can return storage shared with one of its inputs. */
    public boolean mayAliasInput() {
        return aliasKnowledge == GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT;
    }
}
