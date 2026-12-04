package tech.kayys.aljabr.spi.model;

/**
<<<<<<< HEAD
 * Enumeration of capabilities that a {@link ModelFamilyPlugin} may declare.
 * These capability flags drive contract validation and runtime routing.
 * @author bhangun
=======
 * Capabilities that a model-family plugin may declare.
 * These capability flags drive contract validation and runtime routing.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public enum ModelFamilyCapability {
    /** The family supports causal-language-model (text-generation) inference. */
    CAUSAL_LM,
    TOKENIZER,
    MULTIMODAL,
    DIRECT_SAFETENSOR_INFERENCE,
    EMBEDDING,
    VISION,
    CHAT_TEMPLATE,
    AUDIO,
<<<<<<< HEAD
    MOE
=======
    MOE,
    /** The family performs forecasting over ordered temporal observations. */
    TIME_SERIES_FORECASTING
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
