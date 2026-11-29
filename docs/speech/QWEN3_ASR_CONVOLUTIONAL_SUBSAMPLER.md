# Qwen3-ASR convolutional subsampler

## Scope

Qwen3AsrConvSubsampler implements the acoustic encoder's checkpoint-backed convolutional stem and feature projection. It composes Aljabr's existing Conv2d and Linear NN modules; it does not introduce another tensor abstraction or a scalar convolution implementation.

The input contract is a batch of independent log-Mel chunks:

- [chunks, 1, numMelBins, 2 * windowFrames]
- for the 1.7B-hf checkpoint: [chunks, 1, 128, 100]

Each of the three Conv2D stages uses a 3x3 kernel, stride 2, padding 1, followed by GELU. The output is rearranged from NCHW to time-major feature order, flattened across convolution channels and frequency, then projected with a bias-free linear layer to modelDimension.

For the 1.7B-hf checkpoint the resulting geometry is:

| Stage | Channels | Frequency | Time |
|---|---:|---:|---:|
| Input | 1 | 128 | 100 |
| Conv2D 1 | 480 | 64 | 50 |
| Conv2D 2 | 480 | 32 | 25 |
| Conv2D 3 | 480 | 16 | 13 |
| Projection | 1024 | — | 13 |

The flattened projection input is 480 * 16 = 7680 and its output width is 1024.

## Parameter ownership

The Weights record accepts checkpoint tensors in [out,in,kH,kW] and [out,in] layouts. All tensors must belong to one backend and have the exact configured shapes. Construction transfers ownership of these tensors to the NN modules; callers must not mutate or release them afterward. Closing the subsampler releases the parameter tensors.

Input tensors are borrowed and never modified. The returned projection tensor is newly owned by the caller.

## Deliberate boundaries

This class does not add sinusoidal positional embeddings, pack valid frames, derive attention boundaries, run transformer layers, or project into the text model's embedding width. Those are separate encoder stages and will be composed later.

It consumes model-facing log-Mel tensors only. Encoded media decoding and container/codec support remain outside Aljabr's audio model frontend; Suling remains the independent media/codec layer.

## Upstream reference

The implementation follows the Hugging Face Transformers Qwen3-ASR encoder path: three Conv2d operations with kernel 3, stride 2, padding 1 and GELU, followed by a bias-free linear projection of the flattened channel/frequency dimension:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_asr/modeling_qwen3_asr.py
