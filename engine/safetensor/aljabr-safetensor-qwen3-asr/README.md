# Qwen3-ASR audio Safetensors adapter

This module binds the storage-neutral audio checkpoint schema to Aljabr's
shared Safetensors shard loader.

## Borrowed checkpoint tensors

`Qwen3AsrSafetensorCheckpoint` opens single-file or indexed sharded
checkpoints, validates all audio-tower names, shapes, and supported dtypes,
and retains zero-copy tensor views. Views are borrowed and remain valid only
while the checkpoint is open.

## Scalar reference encoder

`Qwen3AsrSafetensorReferenceEncoderFactory.materialize(...)` explicitly
materializes the checkpoint into the existing scalar reference encoder
classes. It requires a caller-supplied heap budget and rejects the operation
before conversion when the estimated retained float payload plus largest
temporary conversion buffer exceeds that budget.

This conversion necessarily allocates Java float arrays because the scalar
reference classes consume arrays. It is for small fixtures and numerical
correctness checks, not production model loading. Large checkpoints should
remain in Safetensors-backed storage and be lowered to Aljabr tensors and
backend operations without this conversion.

The adapter does not implement another Safetensors parser and introduces no
Python, codec, or Suling dependency.

## Tensor-backed acoustic encoder

The model module provides a complete tensor execution path assembled from
ordinary Aljabr tensor parameters:

- `Qwen3AsrConvSubsampler` performs the three Conv2D/GELU stages and projection.
- `Qwen3AsrTensorAudioEncoder` adds chunk-reset sinusoidal positions, packs
  valid chunk outputs, preserves inference-window attention boundaries, runs
  every tensor-backed transformer layer, and applies the post-normalization
  output projector.
- `Qwen3AsrTensorAudioEncoderFactory` assembles those components from the
  storage-neutral parameter names produced by
  `Qwen3AsrAudioCheckpointMapper`.

The encoder factory retains each tensor's backing storage. Consequently the
parameter set may be closed after factory construction; the encoder owns its
retained handles until `close()`. The encoder's output record owns its output
tensor until the record is closed.

Example, assuming the application has selected a backend and prepared a
padded model-facing log-Mel matrix:

```java
var config = Qwen3AsrConfig.qwen3Asr17B().audio();
try (var checkpoint = Qwen3AsrSafetensorCheckpoint.open(loader, modelPath, config);
     var tensorSet = Qwen3AsrSafetensorTensorSet.open(checkpoint, backend)) {
    var encoder = Qwen3AsrTensorAudioEncoderFactory.from(config, tensorSet.parameters());
    tensorSet.close(); // encoder retained its own parameter storage
    try (encoder;
         var output = encoder.compute(logMel, validMelFrames)) {
        Tensor audioStates = output.hiddenStates();
        int[] attentionBoundaries = output.cumulativeSequenceLengths();
        // Feed audioStates and the boundaries to the model's audio/text bridge.
    }
}
```

This path is independent of the Safetensors adapter at the model layer: only
this adapter opens checkpoint storage. It does not materialize model weights
as Java float arrays and does not introduce Python, codecs, or a Suling
dependency. The input log-Mel matrix is a model-facing feature contract; audio
containers and codecs remain outside Aljabr.


## Text-backbone checkpoint binding

\`Qwen3AsrTextSafetensorCheckpoint\` validates the \`thinker.model.*\` namespace
against the storage-neutral \`Qwen3AsrTextCheckpointMapper\`. Audio-tower
entries may coexist in the same single-file or indexed sharded checkpoint;
they are ignored by the text adapter and remain owned by the audio adapter.

The text checkpoint exposes borrowed Safetensors views and can open ordinary
Aljabr tensors without copying payload bytes. For a cohesive parameter
lifecycle, use the shared \`Qwen3AsrSafetensorTensorSet\` overload:

\`\`\`java
var textConfig = Qwen3AsrConfig.qwen3Asr17B().text();
try (var checkpoint = Qwen3AsrTextSafetensorCheckpoint.open(
         loader, modelPath, textConfig, true);
     var parameters = Qwen3AsrSafetensorTensorSet.open(checkpoint, backend)) {
    Tensor embeddings = parameters.tensor("text.embedding.weight");
    // Pass storage-neutral parameters to the shared Qwen3 decoder assembly.
}
\`\`\`

The parameter set owns the opened tensor handles and releases them together.
Each tensor retains the mapped shard-session resources independently, so the
set can outlive the originating checkpoint. The caller must close the set.
This adapter maps storage only; it does not implement a second Qwen decoder,
tokenizer, KV cache, or generation loop.
