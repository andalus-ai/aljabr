/*
 * Aljabr — Audio Encoder
 * Copyright (c) 2026 Kayys.tech
 * SPDX-License-Identifier: Apache-2.0
 */
package tech.kayys.aljabr.audio.encoder;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * One tensor-to-tensor stage in an audio encoder.
 *
 * <p>The input tensor is borrowed for the duration of {@link #compute(Tensor, Object)}.
 * Implementations must not release or mutate it, and must return a distinct,
 * caller-owned tensor. A stage that allocates intermediate tensors remains
 * responsible for releasing them if computation fails.</p>
 *
 * <p>The context type is selected by the composing model. This keeps model
 * policies such as chunk boundaries, masks, and position resets typed without
 * imposing a universal audio-encoder context on every architecture.</p>
 *
 * @param <C> model-selected immutable or request-scoped execution context
 */
public interface AudioEncoderStage<C> extends AutoCloseable {

    /** Stable diagnostic name for this stage within its pipeline. */
    String name();

    /**
     * Computes the next tensor representation.
     *
     * @param input borrowed input tensor
     * @param context model-selected execution context
     * @return a distinct, caller-owned output tensor
     */
    Tensor compute(Tensor input, C context);

    /** Stages with no retained resources may keep the default no-op close. */
    @Override
    default void close() {
    }
}
