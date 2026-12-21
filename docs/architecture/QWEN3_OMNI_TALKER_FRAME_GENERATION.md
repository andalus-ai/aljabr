# Qwen3-Omni Talker frame generation

`Qwen3OmniMoeTalkerFrameGenerator` joins the already implemented tied
codec head and residual Code Predictor into a one-frame generation step.

## Contract

1. The caller supplies one final Talker decoder state with shape
   `[1, talker_hidden_size]`.
2. The generator projects it through the tied codec head and asks the supplied
   sampler to select code group 0.
3. The codec head embeds that selected code using the shared codec embedding
   table and creates a typed `Qwen3OmniMoeTalkerFrameOutput`.
4. The existing Code Predictor generator produces code groups 1 through G-1.
5. The temporary layer-0 embedding is released by the frame generator. The
   final Talker hidden state, codec head, predictor and sampler remain caller
   owned.

The sampler receives absolute code-group indices, including 0 for the Talker
codec head and 1..G-1 for residual groups.

## Scope boundary

This is a single-frame composition helper, not the complete Qwen3-Omni speech
generation loop. It does not create Thinker-conditioned Talker input, execute
the Talker decoder, manage KV cache/incremental attention, coordinate text
termination or stream audio. Those require separate input-projection,
generation-session and Code2Wav increments.
