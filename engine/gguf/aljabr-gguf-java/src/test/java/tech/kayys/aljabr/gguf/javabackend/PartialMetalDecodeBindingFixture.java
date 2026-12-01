package tech.kayys.aljabr.gguf.javabackend;

import java.lang.foreign.MemorySegment;

/** Minimal Metal decode binding fixture exposing only model-buffer registration. */
public final class PartialMetalDecodeBindingFixture {
    public int registerModelBuffer(MemorySegment basePtr, long totalBytes) {
        return 0;
    }
}
