# Qwen3-ASR audio encoder output head

The acoustic transformer output is post-processed by the checkpoint output head:

1. LayerNorm over the 1024-dimensional encoder state (PyTorch default epsilon 1e-5 for this LayerNorm).
2. Linear projection from model dimension to model dimension, with bias.
3. GELU activation.
4. Linear projection from model dimension to configured output dimension, with bias.

For Qwen3-ASR-1.7B-hf, the output dimension is 2048. The output head preserves the token count and changes only the feature width.

Qwen3AsrAudioEncoderOutputHead is a scalar Java reference implementation. Its checkpoint arrays are retained by reference to avoid copying large parameters; callers must not mutate them after construction. The from factory derives dimensions from the audio encoder configuration. Weight loading and tensor/backend lowering remain separate responsibilities.

The class implements Qwen3AsrAudioEncoder.OutputHead, so it can be supplied directly to the encoder assembly without coupling the assembly to checkpoint storage. Its default LayerNorm epsilon matches the framework LayerNorm default used by the upstream reference. An explicit epsilon constructor is available for checkpoint variants that require a different value.

This is model projection logic, not audio codec or media-container logic.
