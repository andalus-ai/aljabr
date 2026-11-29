package tech.kayys.aljabr.converter.ir;

/** Shared bit, floating-point and codebook primitives for GGML quantization decoders. */
final class SafetensorsQuantizationSupport {
    private SafetensorsQuantizationSupport() { }
    private static final int[] MXFP4_VALUES = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    private static final int[] IQ4_NL_VALUES = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static int mxfp4Value(int index) { return MXFP4_VALUES[index]; }
    static int iq4NlValue(int index) { return IQ4_NL_VALUES[index]; }
    static int readUInt16LE(byte[] bytes, int offset) {
        return (bytes[offset] & 0xff) | ((bytes[offset + 1] & 0xff) << 8);
    }
    static long readUInt32LE(byte[] bytes, int offset) {
        return (bytes[offset] & 0xffL) | ((bytes[offset + 1] & 0xffL) << 8)
                | ((bytes[offset + 2] & 0xffL) << 16) | ((bytes[offset + 3] & 0xffL) << 24);
    }
    static float halfToFloat(int low, int high) {
        return Float.float16ToFloat((short) (low | (high << 8)));
    }
    static int decodeIQ3SSignMask(int encoded) {
        return encoded | ((Integer.bitCount(encoded) & 1) << 7);
    }
}
