package tech.kayys.aljabr.diffusion.video;

/**
 * Immutable transformation of a packed video batch.
 *
 * <p>Implementations must not mutate the input batch. A transform may return
 * the input instance when it is a no-op; otherwise it returns an independently
 * owned immutable batch.</p>
 */
@FunctionalInterface
public interface VideoFrameBatchTransform {
    VideoFrameBatch apply(VideoFrameBatch input);
}
