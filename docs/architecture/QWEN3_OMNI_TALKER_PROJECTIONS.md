# Qwen3-Omni Thinker-to-Talker projection checkpoint

The Talker has two independent resize MLPs before its decoder:

- `text_projection` maps Thinker text embeddings into Talker hidden width.
- `hidden_projection` maps Thinker multimodal hidden states into Talker hidden width.

Each projection has `linear_fc1` (Thinker width to Talker intermediate width)
and `linear_fc2` (Talker intermediate width to Talker hidden width), with
checkpoint biases on both layers.

`Qwen3OmniMoeTalkerProjectionCheckpointMapper` validates and binds these
eight tensors independently of the decoder mapper. Returned tensors are
borrowed references; projection modules take ownership when constructed.

This increment establishes checkpoint parity and shape validation only. It
does not yet execute the projections or route text and multimodal segments.

## Projection execution

`Qwen3OmniMoeTalkerInputProjections` executes the two resize MLPs independently:

- `projectText` applies `text_projection` to Thinker token embeddings.
- `projectHidden` applies `hidden_projection` to the selected Thinker multimodal hidden states.

Both use the checkpoint's `linear_fc1 -> SiLU -> linear_fc2` sequence. The
Talker text configuration's `hidden_act` is retained when parsing the
configuration; the execution module currently accepts `silu` and rejects
other activations rather than silently substituting a different function.
The constructor takes ownership of all eight mapped tensors. Inputs are
borrowed and each returned projection tensor is caller-owned.

Inputs are rank-2 `[tokens, thinker_hidden_size]`; outputs are rank-2
`[tokens, talker_hidden_size]`. Thinker layer selection, modality-mask
routing, token alignment, and Talker decoder invocation remain separate
orchestration work and are not performed by this module.
