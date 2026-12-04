/*
 * Aljabr — Audio Encoder
 * Copyright (c) 2026 Kayys.tech
 * SPDX-License-Identifier: Apache-2.0
 */
package tech.kayys.aljabr.audio.encoder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class AudioEncoderPipelineTest {

    @Test
    void executesStagesInOrderAndTransfersOnlyFinalOutputOwnership() {
        CpuBackend backend = new CpuBackend();
        List<String> executions = new ArrayList<>();
        AudioEncoderStage<String> addOne = stage("frontend", executions, 1.0f);
        AudioEncoderStage<String> doubleValues = stage("projection", executions, 2.0f);

        try (backend;
             Tensor input = TensorFactory.of(new float[]{1.0f, 2.0f}, backend, 2);
             AudioEncoderPipeline<String> pipeline =
                     new AudioEncoderPipeline<>(List.of(addOne, doubleValues));
             Tensor output = pipeline.compute(input, "sample-context")) {
            assertArrayEquals(new float[]{4.0f, 6.0f}, output.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[]{1.0f, 2.0f}, input.toFloatArray(), 1.0e-6f);
            assertEquals(List.of("frontend:sample-context", "projection:sample-context"), executions);
            assertEquals(List.of("frontend", "projection"), pipeline.stageNames());
        }
    }

    @Test
    void releasesOwnedIntermediateWhenALaterStageFails() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderStage<Void> first = new AudioEncoderStage<>() {
            @Override public String name() { return "first"; }
            @Override public Tensor compute(Tensor input, Void context) {
                return TensorFactory.of(new float[]{3.0f}, backend, 1);
            }
        };
        AudioEncoderStage<Void> failing = new AudioEncoderStage<>() {
            @Override public String name() { return "failing"; }
            @Override public Tensor compute(Tensor input, Void context) {
                throw new IllegalArgumentException("bad feature shape");
            }
        };

        try (backend;
             Tensor input = TensorFactory.of(new float[]{1.0f}, backend, 1);
             AudioEncoderPipeline<Void> pipeline = new AudioEncoderPipeline<>(List.of(first, failing))) {
            IllegalStateException failure = assertThrows(
                    IllegalStateException.class, () -> pipeline.compute(input, null));
            assertTrue(failure.getMessage().contains("failing"));
            assertTrue(failure.getCause() instanceof IllegalArgumentException);
            assertArrayEquals(new float[]{1.0f}, input.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void rejectsStagesThatReturnTheBorrowedInput() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderStage<Void> aliasing = new AudioEncoderStage<>() {
            @Override public String name() { return "aliasing"; }
            @Override public Tensor compute(Tensor input, Void context) { return input; }
        };
        try (backend;
             Tensor input = TensorFactory.of(new float[]{1.0f}, backend, 1);
             AudioEncoderPipeline<Void> pipeline = new AudioEncoderPipeline<>(List.of(aliasing))) {
            assertThrows(IllegalStateException.class, () -> pipeline.compute(input, null));
            assertArrayEquals(new float[]{1.0f}, input.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void closesStagesInReverseOrderAndOnlyOnce() {
        List<String> closed = new ArrayList<>();
        AudioEncoderStage<Void> first = closeTrackingStage("first", closed);
        AudioEncoderStage<Void> second = closeTrackingStage("second", closed);
        AudioEncoderPipeline<Void> pipeline = new AudioEncoderPipeline<>(List.of(first, second));

        pipeline.close();
        pipeline.close();

        assertEquals(List.of("second", "first"), closed);
        assertFalse(closed.isEmpty());
    }

    @Test
    void rejectsAnEmptyPipeline() {
        assertThrows(IllegalArgumentException.class, () -> new AudioEncoderPipeline<>(List.of()));
    }

    private static AudioEncoderStage<String> stage(
            String name, List<String> executions, float multiplier) {
        return new AudioEncoderStage<>() {
            @Override public String name() { return name; }

            @Override
            public Tensor compute(Tensor input, String context) {
                executions.add(name + ":" + context);
                float[] values = input.toFloatArray();
                for (int index = 0; index < values.length; index++) {
                    values[index] = (values[index] + (multiplier == 1.0f ? 1.0f : 0.0f)) * multiplier;
                }
                return TensorFactory.of(values, input.backend(), input.shape().dims());
            }
        };
    }

    private static AudioEncoderStage<Void> closeTrackingStage(String name, List<String> closed) {
        return new AudioEncoderStage<>() {
            @Override public String name() { return name; }
            @Override public Tensor compute(Tensor input, Void context) {
                return TensorFactory.of(input.toFloatArray(), input.backend(), input.shape().dims());
            }
            @Override public void close() { closed.add(name); }
        };
    }
}
