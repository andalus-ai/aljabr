# Qwen3-ASR audio checkpoint mapping

The model module defines a storage-neutral checkpoint schema for the Hugging Face
Qwen3-ASR audio tower. It maps the exact `thinker.audio_tower.` namespace to
stable Aljabr parameter names and validates tensor shapes before model
construction.

## Scope

The schema includes:

- Three convolution layers and the bias-free convolution output projection.
- Every acoustic transformer layer: Q/K/V/output attention projections,
  attention LayerNorm, feed-forward projections, and final LayerNorm.
- The post-encoder LayerNorm and two-layer audio-to-text projection head.

Text decoder tensors are intentionally ignored. This allows the audio tower
to be loaded independently and prevents a partial audio loader from claiming
to validate the entire multimodal checkpoint.

## Storage boundary

`Qwen3AsrAudioCheckpointMapper` performs no I/O and has no Safetensors
dependency. It accepts tensor metadata and produces checkpoint-name to
parameter-name bindings. A storage adapter should use Aljabr's shared
`SafetensorShardLoader` / `SafetensorTensor` APIs to inspect and retain
payloads; it must not implement another Safetensors parser.

Supported checkpoint dtypes are F32, F16, and BF16. The mapper validates
names, shapes, and dtype metadata before tensor materialization. The mapped
Safetensors session must remain alive for as long as its tensor views are used,
or the adapter must explicitly transfer parameters into owned Aljabr tensors.

This increment maps the acoustic tower only. Text-backbone mapping and
end-to-end generation are separate follow-up work.
