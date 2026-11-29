package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;

/** Routes a GGML tensor block to its quantization-family decoder. */
final class SafetensorsQuantizationDecoder {
    private SafetensorsQuantizationDecoder() { }

    static void decode(String type, byte[] source, int base, ByteBuffer output, int blockIndex)
            throws IOException {
        switch (type) {
            case "Q1_0", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0" ->
                    SafetensorsScalarQuantizationDecoder.decode(type, source, base, output);
            case "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K" ->
                    SafetensorsKQuantizationDecoder.decode(type, source, base, output, blockIndex);
            case "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS" ->
                    SafetensorsIqQuantizationDecoder.decode(type, source, base, output);
            case "TQ1_0", "TQ2_0" -> SafetensorsTernaryQuantizationDecoder.decode(type, source, base, output);
            case "MXFP4", "NVFP4" -> SafetensorsFp4QuantizationDecoder.decode(type, source, base, output);
            default -> throw new IOException("No quantization decoder registered for GGML type " + type);
        }
    }
}
