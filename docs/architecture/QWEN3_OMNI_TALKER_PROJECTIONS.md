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
