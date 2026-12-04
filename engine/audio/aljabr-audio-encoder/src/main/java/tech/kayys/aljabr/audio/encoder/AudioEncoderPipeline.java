/*
 * Aljabr — Audio Encoder
 * Copyright (c) 2026 Kayys.tech
 * SPDX-License-Identifier: Apache-2.0
 */
package tech.kayys.aljabr.audio.encoder;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;
import java.util.Set;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Composes model-supplied tensor stages into an audio encoder execution path.
 *
 * <p>The pipeline deliberately does not define feature extraction, PCM
 * decoding, chunk planning, padding, attention masks, or checkpoint layouts.
 * Those policies differ across model families and remain in their respective
 * model adapters. The pipeline owns only stage ordering and intermediate
 * tensor lifetime.</p>
 *
 * <p>The input is borrowed and remains owned by the caller. Each stage must
 * return a distinct owned tensor. Intermediate outputs are released after
 * the following stage completes; ownership of the final output is transferred
 * to the caller. Closing the pipeline closes its stages in reverse order.</p>
 *
 * @param <C> model-selected execution context shared by the stages
 */
public final class AudioEncoderPipeline<C> implements AutoCloseable {
    private final List<AudioEncoderStage<C>> stages;
    private boolean closed;

    public AudioEncoderPipeline(List<? extends AudioEncoderStage<C>> stages) {
        Objects.requireNonNull(stages, "stages");
        if (stages.isEmpty()) {
            throw new IllegalArgumentException("audio encoder pipeline must contain at least one stage");
        }
        this.stages = List.copyOf(stages);
        for (AudioEncoderStage<C> stage : this.stages) {
            Objects.requireNonNull(stage, "stage");
            if (stage.name() == null || stage.name().isBlank()) {
                throw new IllegalArgumentException("audio encoder stage name must not be blank");
            }
        }
    }

    /**
     * Runs the stages in declaration order.
     *
     * @param input borrowed input tensor
     * @param context model-selected execution context
     * @return caller-owned final tensor; caller must release it
     */
    public Tensor compute(Tensor input, C context) {
        Objects.requireNonNull(input, "input");
        if (closed) {
            throw new IllegalStateException("audio encoder pipeline is closed");
        }

        Tensor current = input;
        boolean ownsCurrent = false;
        try {
            for (AudioEncoderStage<C> stage : stages) {
                Tensor next;
                try {
                    next = Objects.requireNonNull(stage.compute(current, context),
                            "audio encoder stage '" + stage.name() + "' returned null");
                } catch (RuntimeException failure) {
                    throw new IllegalStateException(
                            "audio encoder stage '" + stage.name() + "' failed", failure);
                }
                if (next == current) {
                    throw new IllegalStateException(
                            "audio encoder stage '" + stage.name() + "' must return a distinct tensor");
                }
                if (ownsCurrent) {
                    current.release();
                }
                current = next;
                ownsCurrent = true;
            }
            Tensor output = current;
            ownsCurrent = false;
            return output;
        } finally {
            if (ownsCurrent) {
                current.release();
            }
        }
    }

    public List<String> stageNames() {
        return stages.stream().map(AudioEncoderStage::name).toList();
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        RuntimeException failure = null;
        Set<AudioEncoderStage<C>> closedStages =
                Collections.newSetFromMap(new IdentityHashMap<>());
        for (int index = stages.size() - 1; index >= 0; index--) {
            AudioEncoderStage<C> stage = stages.get(index);
            if (!closedStages.add(stage)) {
                continue;
            }
            try {
                stage.close();
            } catch (Exception closeFailure) {
                RuntimeException wrapped = closeFailure instanceof RuntimeException runtime
                        ? runtime
                        : new IllegalStateException(
                                "failed to close audio encoder stage '" + stage.name() + "'", closeFailure);
                if (failure == null) {
                    failure = wrapped;
                } else {
                    failure.addSuppressed(wrapped);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }
}
