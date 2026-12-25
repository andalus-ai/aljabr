package tech.kayys.aljabr.core.backend;

/**
 * Describes the backing-storage relationship of one backend operation output.
 *
 * <p>This is a conservative execution contract, not an observation of a
 * particular tensor instance. {@link Behavior#FRESH_OUTPUT} guarantees a
 * distinct backing allocation that does not alias any input or any other live
 * output from this backend. Alias behaviors identify the input slot involved.
 * {@link Behavior#UNKNOWN} makes no allocation or aliasing promise.</p>
 */
public record TensorOutputStorageContract(Behavior behavior, int inputIndex) {

    public enum Behavior {
        /** Result owns a distinct backing allocation, independent of inputs and other live outputs. */
        FRESH_OUTPUT,
        /** Result is the same logical tensor/storage as the selected input. */
        ALIASES_INPUT,
        /** Result may be a view or materialization of the selected input. */
        MAY_ALIAS_INPUT,
        /** Backend makes no storage relationship guarantee. */
        UNKNOWN
    }

    public TensorOutputStorageContract {
        java.util.Objects.requireNonNull(behavior, "behavior");
        if ((behavior == Behavior.ALIASES_INPUT || behavior == Behavior.MAY_ALIAS_INPUT)
                ? inputIndex < 0
                : inputIndex != -1) {
            throw new IllegalArgumentException(
                    "inputIndex must identify an input only for alias-related behaviors");
        }
    }

    public static TensorOutputStorageContract freshOutput() {
        return new TensorOutputStorageContract(Behavior.FRESH_OUTPUT, -1);
    }

    public static TensorOutputStorageContract aliasesInput(int inputIndex) {
        return new TensorOutputStorageContract(Behavior.ALIASES_INPUT, inputIndex);
    }

    public static TensorOutputStorageContract mayAliasInput(int inputIndex) {
        return new TensorOutputStorageContract(Behavior.MAY_ALIAS_INPUT, inputIndex);
    }

    public static TensorOutputStorageContract unknown() {
        return new TensorOutputStorageContract(Behavior.UNKNOWN, -1);
    }
}
