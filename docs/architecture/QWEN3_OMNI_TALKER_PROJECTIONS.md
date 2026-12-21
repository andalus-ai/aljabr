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

## Thinker conditioning and modality routing

`Qwen3OmniMoeTalkerConditioner` is the next boundary after projection
execution. It accepts token-major Thinker embeddings and the ordered
Thinker hidden-state list, selects the configured `accept_hidden_layer`
index, and routes each token row independently:

- Text rows (mask value `0`) use `text_projection` on Thinker embeddings.
- Audio, image, and video rows (mask value `1`) use `hidden_projection`
  on the selected Thinker hidden state.

The binary mask is one byte per flattened token row. The output retains the
input token order and has shape `[tokens, talker_hidden_size]`. The selected
layer index is zero-based, matching the upstream indexing of the hidden-state
tuple. Empty modality subsets are skipped; no projection is invoked for an
empty selection.

This component does not construct chat-role segments, filter user tokens,
create assistant codec/speaker prefix tokens, or call the Talker decoder.
Those are subsequent sequence-assembly and generation responsibilities.
The conditioner takes ownership of the projection module and closes it when
closed. The current contract is one flattened token sequence; batched padding
and per-example compaction are deliberately not inferred here.
