# Qwen3-Omni Talker incremental KV decoding

`Qwen3OmniMoeTalkerDecoder.forwardIncremental` executes one Talker token against a caller-owned `KVCacheSession`.

## Cache contract

- Cache layout must have one layer entry per Talker decoder layer and match each layer's KV-head count and head dimension.
- The next token position is the session's current committed length.
- Each decoder layer applies Q/K normalization and RoPE at that absolute position, writes the rotated K and unrotated V vectors, then attends over the cached prefix plus the current token.
- The decoder commits the new position only after all layers and final normalization complete.
- The caller owns `KVCacheSession` and `KVCacheStorage`; the decoder does not close or reset them.

The method accepts exactly one hidden-state row `[1, hiddenSize]`. Prefill can therefore be performed by feeding the assembled Talker prefix one token at a time through the same method. This is a correctness-first path using the backend-neutral cache session and host-array transfer contract. Backend-native cache attention and batched/paged prefill optimizations remain separate work.

## Validation

The CPU test compares token-by-token cached decoding against the existing full causal decoder for the same two-token input. CI results are authoritative.
