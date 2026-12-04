package tech.kayys.aljabr.core.tensor.lazy;

/**
 * Enumeration of operation types supported by the computation graph.
 * These map to methods on the ComputeBackend.
 * @author bhangun
 */
public enum OpType {
    // Structural
    CONSTANT,
<<<<<<< HEAD
=======
    CONTIGUOUS,
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    // Arithmetic
    ADD,
    SUB,
    MUL,
    DIV,
    ADD_SCALAR,
    MUL_SCALAR,
    DIV_SCALAR,

    // Matmul
    MATMUL,

    // Shape & Indexing
    RESHAPE,
    SLICE,
    INDEX_SELECT,
    INDEX_ADD,
    CAT,
    SPLIT,
    FLATTEN,
    UNSQUEEZE,
    SQUEEZE,
    TRANSPOSE,

    // Activations
    RELU,
    SIGMOID,
    TANH,
    GELU,
    SILU,

    // Math
    POW,
    SIGN,
    ABS,
    SQRT,
    EXP,
    LOG,

    // Reductions
    SUM,
    MEAN,
    MAX,

    // Normalization
    SOFTMAX,
    LOG_SOFTMAX,
    LAYER_NORM,
    RMS_NORM,
    BATCH_NORM,

    // NN Layers
    ATTENTION,
    CONV2D,
    MAX_POOL_2D,
    ADAPTIVE_AVG_POOL_2D,
    UPSAMPLE_NEAREST_2D,
    DROPOUT,
    EMBEDDING,
    ROPE,

    // Loss
    CROSS_ENTROPY,
    BINARY_CROSS_ENTROPY,

    // Device & Types
    CAST,
    TO,
    ZEROS_LIKE
}
