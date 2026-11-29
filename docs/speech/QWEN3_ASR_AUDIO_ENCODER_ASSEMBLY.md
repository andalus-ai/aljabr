# Qwen3-ASR audio encoder assembly

The Qwen3-ASR audio encoder assembly connects the existing scalar reference
stages for one sample:

1. Split padded log-Mel input into fixed chunks of `2 * windowFrames`.
2. Run the three-stage Conv2D frontend independently on each fixed-size chunk.
3. Add the sinusoidal position table from position zero for every chunk.
4. Trim each chunk to the valid convolution output length derived from its
   valid Mel-frame count.
5. Pack valid tokens and construct cumulative attention boundaries. A boundary
   is emitted after each configured inference window or the final valid chunk.
6. Apply each acoustic transformer layer using those boundaries.
7. Delegate post LayerNorm, the first projection, activation, and final
   projection to the supplied output-head adapter.

For the 1.7B configuration, chunks contain 100 Mel frames and an inference
window contains eight chunks (800 Mel frames). The padded feature length must
be a multiple of 100. The final chunk may contain fewer valid frames; its
convolution input remains padded to 100 while only valid output tokens are
packed.

The implementation is a scalar Java orchestration/reference path. Its
`OutputHead` is deliberately an adapter boundary so checkpoint loading and
post-encoder tensor operations can be implemented without making this
orchestrator a weight container or duplicating Aljabr tensor functionality.
Production execution must lower the same sequence and boundary contract to
Aljabr tensor/backend operations.

This layer operates on model-facing log-Mel features. It does not decode audio
containers or implement codecs; those responsibilities remain outside Aljabr's
model frontend and can be provided by Suling.
