# Qwen3-ASR audio Safetensors adapter

`aljabr-safetensor-qwen3-asr` connects the storage-neutral audio checkpoint
schema to Aljabr's shared Safetensors shard loader.

```java
try (var checkpoint = Qwen3AsrSafetensorCheckpoint.open(
        shardLoader, modelDirectory, Qwen3AsrConfig.qwen3Asr17B().audio())) {
    var q = checkpoint.tensor("encoder.layers.0.attention.query.weight");
    // Use the borrowed view while the checkpoint remains open.
}
```

The adapter supports single-file and indexed sharded checkpoints through
`SafetensorShardLoader`. It opens only the audio-tower tensors, validates
all expected names, shapes, and supported dtypes, and retains zero-copy views.
The session is owned by the checkpoint; returned tensor views are borrowed
and become invalid after close.

The adapter does not materialize a second float-array copy of the full
checkpoint, implement Safetensors parsing, or load text-decoder parameters.
