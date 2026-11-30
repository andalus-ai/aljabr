# Shared Qwen3 decoder layer

The Qwen3 model module owns the reusable decoder-block composition. Qwen3-ASR
uses the same text-backbone block; it must not grow a second decoder
implementation under the ASR model package.

## Scope

\`Qwen3DecoderLayer\` implements one pre-normalized causal decoder block:

1. Input RMSNorm.
2. Q, K and V projections, with GQA geometry (\`queryHeads\` versus
   \`keyValueHeads\`).
3. Per-head Q/K RMSNorm, followed by split-half (NeoX) RoPE.
4. Causal grouped-query attention through the shared backend attention
   capability.
5. Output projection and residual connection.
6. Post-attention RMSNorm and SwiGLU (\`SiLU(gate) * up\`) feed-forward.
7. Feed-forward down projection and residual connection.

The layer deliberately reuses Aljabr's \`GroupedQueryAttention\`,
\`RotaryEmbedding\`, and tensor RMSNorm operation. It does not implement an
attention kernel, RoPE kernel, tokenizer, embeddings table, final model norm,
logits head, generation loop, or serving policy.

## Storage-neutral parameter contract

The layer accepts either a layer-local map using the names below, or the complete model parameter map from `Qwen3AsrTextCheckpointMapper` plus a zero-based layer index. The latter selects `text.layers.{index}.` automatically. In both cases the supplied Aljabr tensors are borrowed:

| Parameter | Shape |
|---|---|
| \`attention_norm.scale\` | [hidden] |
| \`attention.query.weight\` | [query_heads * head_dim, hidden] |
| \`attention.key.weight\` | [kv_heads * head_dim, hidden] |
| \`attention.value.weight\` | [kv_heads * head_dim, hidden] |
| \`attention.output.weight\` | [hidden, query_heads * head_dim] |
| \`attention.query_norm.scale\` | [head_dim] |
| \`attention.key_norm.scale\` | [head_dim] |
| \`feed_forward_norm.scale\` | [hidden] |
| \`feed_forward.gate.weight\` | [intermediate, hidden] |
| \`feed_forward.up.weight\` | [intermediate, hidden] |
| \`feed_forward.down.weight\` | [hidden, intermediate] |

This aligns with the text parameter names produced by
\`Qwen3AsrTextCheckpointMapper\`. Checkpoint adapters map their source names to
this contract; the decoder has no Safetensors or GGUF dependency.

The layer retains each supplied tensor's storage without copying. The caller
keeps ownership of its original tensors and may close the source parameter set
after construction. The layer owns and releases its retained handles on close.

## Execution contract

Input and output hidden states have shape \`[batch, sequence, hidden]\`.
Position IDs are a batch-major array of length \`batch * sequence\`. The
backend applies causal attention. The current layer evaluates the visible
sequence prefix passed to it; request-scoped cache admission, commit,
speculative truncation and streaming decode are separate model-execution
responsibilities and are not claimed by this block.

## Flow

\`\`\`mermaid
flowchart TD
  X[Hidden states] --> N1[Input RMSNorm]
  N1 --> Q[Q projection]
  N1 --> K[K projection]
  N1 --> V[V projection]
  Q --> QN[Q head RMSNorm]
  K --> KN[K head RMSNorm]
  QN --> R[Split-half RoPE]
  KN --> R
  R --> GQA[Causal GQA]
  V --> GQA
  GQA --> O[Output projection]
  X --> A[Residual add]
  O --> A
  A --> N2[Post-attention RMSNorm]
  N2 --> Gate[Gate projection + SiLU]
  N2 --> Up[Up projection]
  Gate --> Mul[Elementwise multiply]
  Up --> Mul
  Mul --> Down[Down projection]
  A --> B[Residual add]
  Down --> B
  B --> Y[Output hidden states]
\`\`\`

## Qwen3-ASR 1.7B configuration

The shared layer is configured with hidden size 2048, intermediate size 6144,
16 query heads, 8 KV heads, head dimension 128, RMS epsilon 1e-6, and RoPE
theta 1e6. These values are supplied by the model configuration; they are not
hard-coded into the reusable decoder layer.

## Example

\`\`\`java
try (var layer = new Qwen3DecoderLayer(config, textParameterSet.parameters(), layerIndex);
     var hidden = layer.forward(inputEmbeddings, positionIds)) {
    // Continue with the next decoder layer.
}
\`\`\`

The decoder block is a reusable model primitive, not an inference-serving
endpoint. AQLI remains responsible for request scheduling and serving
orchestration; Tafkir remains responsible for training workflows.
