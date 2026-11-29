package tech.kayys.aljabr.backend.hat;

/**
 * Result and explicit host-transfer accounting for one staged HAT KV decode.
 *
 * @param output row-major {@code [queryHeads, headDimension]} output
 * @param kvBytesStaged bytes read from the logical cache and copied into HAT buffers
 * @param queryBytesStaged bytes copied from the query into HAT memory
 * @param outputBytesCopied bytes copied from HAT memory back to the Java result
 * @param stagingNanos time spent reading cache values and populating HAT input buffers
 * @param dispatchNanos time spent in HAT dispatch (including backend synchronization)
 * @param copyOutNanos time spent copying the result back to Java memory
 */
public record HatKVCacheAttentionResult(
        float[] output,
        long kvBytesStaged,
        long queryBytesStaged,
        long outputBytesCopied,
        long stagingNanos,
        long dispatchNanos,
        long copyOutNanos) {

    public HatKVCacheAttentionResult {
        output = output.clone();
        if (kvBytesStaged < 0 || queryBytesStaged < 0 || outputBytesCopied < 0
                || stagingNanos < 0 || dispatchNanos < 0 || copyOutNanos < 0) {
            throw new IllegalArgumentException("staging metrics must not be negative");
        }
    }

    @Override
    public float[] output() {
        return output.clone();
    }
}
