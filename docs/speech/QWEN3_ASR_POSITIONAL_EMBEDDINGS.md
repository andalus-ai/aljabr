# Qwen3-ASR sinusoidal audio positions

The 1.7B-hf audio encoder uses a fixed sinusoidal table with 13 positions, 1024 channels, and max_timescale 10000.

For half = channels / 2:
- log_increment = ln(max_timescale) / (half - 1)
- inverse_timescale[i] = exp(-log_increment * i)
- scaled_time[position][i] = position * inverse_timescale[i]
- output channels contain all sine values followed by all cosine values.

Each 100-frame convolution chunk produces 13 positions. The positional table is added independently to each chunk before transformer packing. Every chunk therefore starts at position zero; positions must not continue globally across concatenated chunks.

The component provides defensive table slices, single-chunk addition, and chunk-wise addition. Returned arrays are newly allocated; input arrays and the internal table are not exposed for mutation.

Reference: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_asr/modeling_qwen3_asr.py
