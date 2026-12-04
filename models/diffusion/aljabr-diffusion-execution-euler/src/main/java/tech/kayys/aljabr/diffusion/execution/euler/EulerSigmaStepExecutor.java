package tech.kayys.aljabr.diffusion.execution.euler;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.diffusion.execution.api.SigmaPredictionConverter;
import tech.kayys.aljabr.diffusion.execution.api.SigmaStepContext;
import tech.kayys.aljabr.diffusion.execution.api.SigmaStepExecutor;

/**
 * Stateless explicit Euler integrator for a reverse sigma-space transition.
 *
 * <p>Given a model-family supplied derivative {@code d}, this executor applies
 * {@code sample + d * (nextSigma - sigma)}. It does not decide how a denoiser
 * prediction maps to {@code d}; that responsibility belongs to the converter.</p>
 */
public final class EulerSigmaStepExecutor implements SigmaStepExecutor {

    @Override
    public Tensor execute(
            Tensor sample,
            Tensor modelOutput,
            SigmaStepContext context,
            SigmaPredictionConverter converter) {
        Objects.requireNonNull(sample, "sample");
        Objects.requireNonNull(modelOutput, "modelOutput");
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(converter, "converter");

        if (converter.predictionType() != context.predictionType()) {
            throw new IllegalArgumentException(
                    "Converter prediction type " + converter.predictionType()
                            + " does not match step prediction type " + context.predictionType());
        }

<<<<<<< HEAD
=======
        if (!sample.shape().equals(modelOutput.shape())) {
            throw new IllegalArgumentException(
                    "Model output shape " + modelOutput.shape()
                            + " does not match sample shape " + sample.shape());
        }
        if (sample.backend() != modelOutput.backend()) {
            throw new IllegalArgumentException(
                    "Sample and model output must use the same compute backend");
        }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        float deltaSigma = (float) context.deltaSigma();
        if (!Float.isFinite(deltaSigma)) {
            throw new IllegalArgumentException(
                    "Sigma delta cannot be represented by the tensor scalar API: "
                            + context.deltaSigma());
        }

        Tensor derivative = Objects.requireNonNull(
                converter.toDerivative(sample, modelOutput, context),
                "converter returned a null derivative");
<<<<<<< HEAD
=======
        // The converter contract requires a newly owned tensor. Check identity
        // before entering try-with-resources so a broken converter cannot cause
        // this executor to close either borrowed input.
        if (derivative == sample || derivative == modelOutput) {
            throw new IllegalArgumentException(
                    "Derivative must not alias the borrowed sample or model output");
        }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        try (derivative) {
            if (!sample.shape().equals(derivative.shape())) {
                throw new IllegalArgumentException(
                        "Derivative shape " + derivative.shape()
                                + " does not match sample shape " + sample.shape());
            }
<<<<<<< HEAD
=======
            if (sample.backend() != derivative.backend()) {
                throw new IllegalArgumentException(
                        "Derivative must use the same compute backend as the sample");
            }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            try (Tensor scaledDerivative = derivative.mul(deltaSigma)) {
                return sample.add(scaledDerivative);
            }
        }
    }
}
