# Qwen3-ASR model capability

This module owns Qwen3-ASR model configuration, acoustic feature preparation, the acoustic encoder, and model-facing multimodal sequence contracts. It does not own audio container or codec implementations; applications may use Suling or another media provider to decode audio before feature extraction.

## Audio-to-text embedding bridge

Qwen3AsrAudioTextBridge connects the completed tensor-backed acoustic encoder to the shared Qwen text backbone. The caller supplies:

- text token IDs and their token embeddings, shaped [tokens, hidden];
- projected acoustic states from Qwen3AsrTensorAudioEncoder, shaped [audio_tokens, hidden];
- the configured audio placeholder token ID.

The bridge replaces exactly one placeholder row with the acoustic state sequence and returns expanded embeddings plus aligned token-ID metadata. It does not implement the text decoder, tokenizer, prompt template, KV cache, or generation loop. Those remain responsibilities of reusable Qwen backbone and runtime capabilities rather than being copied into this model adapter.

The bridge requires both tensors to use the same backend and dtype. Its result owns a new tensor and is AutoCloseable.

## Scope boundary

- Audio decoding, codecs, containers, and general PCM media support: external media provider (for example Suling).
- Qwen-specific log-Mel extraction, acoustic encoder, and audio/text splice: this model module.
- Text tokenization, Qwen decoder layers, KV cache, and token generation: shared Qwen text-model/runtime capabilities.
- Safetensors parsing and checkpoint storage: Safetensors adapter module.
