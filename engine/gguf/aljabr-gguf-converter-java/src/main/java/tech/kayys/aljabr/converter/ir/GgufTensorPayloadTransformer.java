package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.channels.FileChannel;

/** Streams one source tensor representation into its GGUF target representation. */
public interface GgufTensorPayloadTransformer {
    long outputLength(long sourceLength, long elements) throws IOException;

    void transform(FileChannel source, long sourceOffset, long sourceLength,
                   FileChannel target) throws IOException;
}
