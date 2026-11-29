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
