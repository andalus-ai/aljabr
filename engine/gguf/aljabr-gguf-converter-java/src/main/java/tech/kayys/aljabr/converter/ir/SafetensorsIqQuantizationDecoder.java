package tech.kayys.aljabr.converter.ir;

import java.nio.ByteBuffer;

/** Focused SafetensorsIqQuantizationDecoder GGML block decoders used by the Safetensors adapter. */
final class SafetensorsIqQuantizationDecoder {
    private SafetensorsIqQuantizationDecoder() { }

static void decode(String type, byte[] source, int base, ByteBuffer values) {
        switch (type) {
            case "IQ1_M" -> dequantizeIQ1MBlock(source, base, values);
            case "IQ1_S" -> dequantizeIQ1SBlock(source, base, values);
            case "IQ2_XXS" -> dequantizeIQ2XXSBlock(source, base, values);
            case "IQ2_XS" -> dequantizeIQ2XSBlock(source, base, values);
            case "IQ2_S" -> dequantizeIQ2SBlock(source, base, values);
            case "IQ3_XXS" -> dequantizeIQ3XXSBlock(source, base, values);
            case "IQ3_S" -> dequantizeIQ3SBlock(source, base, values);
            case "IQ4_NL" -> dequantizeIQ4NLBlock(source, base, values);
            case "IQ4_XS" -> dequantizeIQ4XSBlock(source, base, values);
            default -> throw new IllegalArgumentException("Unsupported IQ type: " + type);
        }
    }

    /**
     * GGML block_iq2_s layout: fp16 scale, 32 grid-index bytes, 32 packed sign
     * bytes, eight grid-index high-bit bytes, and eight packed scale bytes.
     * Each 32-value group contains four eight-value grid vectors; the low and
     * high scale nibbles apply to the first and second pair of vectors.
     */
    private static void dequantizeIQ2SBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsOffset = base + 2;
        int signsOffset = qsOffset + 32;
        int qhOffset = base + 66;
        int scalesOffset = base + 74;

        for (int group = 0; group < 8; group++) {
            int packedScales = source[scalesOffset + group] & 0xff;
            float firstScale = scale * (0.5f + (packedScales & 0x0f)) * 0.25f;
            float secondScale = scale * (0.5f + (packedScales >>> 4)) * 0.25f;
            int highBits = source[qhOffset + group] & 0xff;
            for (int vector = 0; vector < 4; vector++) {
                int gridIndex = (source[qsOffset + group * 4 + vector] & 0xff)
                        | ((highBits << (8 - 2 * vector)) & 0x300);
                int signs = source[signsOffset + group * 4 + vector] & 0xff;
                float vectorScale = vector < 2 ? firstScale : secondScale;
                for (int lane = 0; lane < 8; lane++) {
                    float sign = (signs & (1 << lane)) != 0 ? -1.0f : 1.0f;
                    output.putFloat(vectorScale * Iq2SGrid.value(gridIndex, lane) * sign);
                }
            }
        }
    }

    /**
     * GGML block_iq2_xs layout: fp16 scale, 32 little-endian 16-bit
     * grid/sign words, then eight packed scale bytes. Each scale byte
     * supplies two four-bit subgroup scales.
     */
    private static void dequantizeIQ2XSBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsOffset = base + 2;
        int scalesOffset = base + 66;
        for (int group = 0; group < 8; group++) {
            int packedScales = source[scalesOffset + group] & 0xff;
            float[] groupScales = {
                    scale * (0.5f + (packedScales & 0x0f)) * 0.25f,
                    scale * (0.5f + (packedScales >>> 4)) * 0.25f
            };
            for (int vector = 0; vector < 4; vector++) {
                int wordOffset = qsOffset + (group * 4 + vector) * 2;
                int packed = (source[wordOffset] & 0xff) | ((source[wordOffset + 1] & 0xff) << 8);
                int gridIndex = packed & 0x1ff;
                int signs = SafetensorsQuantizationSupport.decodeIQ3SSignMask((packed >>> 9) & 0x7f);
                float vectorScale = groupScales[vector / 2];
                for (int lane = 0; lane < 8; lane++) {
                    float sign = (signs & (1 << lane)) != 0 ? -1.0f : 1.0f;
                    output.putFloat(vectorScale * Iq2XSGrid.value(gridIndex, lane) * sign);
                }
            }
        }
    }

    /** Decodes IQ1_M using IQ1_S grid vectors and the mixed-scale block header. */
    private static void dequantizeIQ1MBlock(byte[] source, int base, ByteBuffer values) {
        int scalesBase = base + 48;
        int scale0 = SafetensorsQuantizationSupport.readUInt16LE(source, scalesBase);
        int scale1 = SafetensorsQuantizationSupport.readUInt16LE(source, scalesBase + 2);
        int scale2 = SafetensorsQuantizationSupport.readUInt16LE(source, scalesBase + 4);
        int scale3 = SafetensorsQuantizationSupport.readUInt16LE(source, scalesBase + 6);
        int packedScale = (scale0 >>> 12)
                | ((scale1 >>> 8) & 0x00f0)
                | ((scale2 >>> 4) & 0x0f00)
                | (scale3 & 0xf000);
        float scale = SafetensorsQuantizationSupport.halfToFloat(packedScale & 0xff, (packedScale >>> 8) & 0xff);

        int qsBase = base;
        int qhBase = base + 32;
        for (int subBlock = 0; subBlock < 8; subBlock++) {
            int packedScaleWord = SafetensorsQuantizationSupport.readUInt16LE(source, scalesBase + (subBlock / 2) * 2);
            int shift = 6 * (subBlock % 2);
            float firstScale = scale * (2 * ((packedScaleWord >>> shift) & 0x07) + 1);
            float secondScale = scale * (2 * ((packedScaleWord >>> (shift + 3)) & 0x07) + 1);
            int qh0 = source[qhBase + subBlock * 2] & 0xff;
            int qh1 = source[qhBase + subBlock * 2 + 1] & 0xff;
            for (int vector = 0; vector < 4; vector++) {
                int packedHigh = vector < 2 ? qh0 : qh1;
                int highShift = (vector & 1) * 4;
                int signMask = (vector & 1) == 0 ? 0x08 : 0x80;
                int gridIndex = (source[qsBase + subBlock * 4 + vector] & 0xff)
                        | (((packedHigh >>> highShift) & 0x07) << 8);
                float delta = (packedHigh & signMask) != 0 ? -0.125f : 0.125f;
                float vectorScale = vector < 2 ? firstScale : secondScale;
                for (int element = 0; element < 8; element++) {
                    values.putFloat(vectorScale * (Iq1SGrid.value(gridIndex, element) + delta));
                }
            }
        }
    }

    /** Decodes one 256-value IQ1_S block using canonical 8-value grid vectors. */
    private static void dequantizeIQ1SBlock(byte[] source, int base, ByteBuffer values) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsBase = base + 2;
        int qhBase = qsBase + 32;
        for (int subBlock = 0; subBlock < 8; subBlock++) {
            int packed = (source[qhBase + subBlock * 2] & 0xff)
                    | ((source[qhBase + subBlock * 2 + 1] & 0xff) << 8);
            float subScale = scale * (2 * ((packed >>> 12) & 0x07) + 1);
            float delta = (packed & 0x8000) != 0 ? -0.125f : 0.125f;
            for (int group = 0; group < 4; group++) {
                int gridIndex = (source[qsBase + subBlock * 4 + group] & 0xff)
                        | (((packed >>> (group * 3)) & 0x07) << 8);
                for (int element = 0; element < 8; element++) {
                    values.putFloat(subScale * (Iq1SGrid.value(gridIndex, element) + delta));
                }
            }
        }
    }

    private static void dequantizeIQ2XXSBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsOffset = base + 2;
        for (int group = 0; group < 8; group++) {
            int groupOffset = qsOffset + group * 8;
            long packedSignsAndScale = SafetensorsQuantizationSupport.readUInt32LE(source, groupOffset + 4);
            float groupScale = scale * (0.5f + ((packedSignsAndScale >>> 28) & 0x0fL)) * 0.25f;
            for (int vector = 0; vector < 4; vector++) {
                int gridIndex = source[groupOffset + vector] & 0xff;
                int signs = SafetensorsQuantizationSupport.decodeIQ3SSignMask((int) ((packedSignsAndScale >>> (vector * 7)) & 0x7fL));
                for (int lane = 0; lane < 8; lane++) {
                    float sign = (signs & (1 << lane)) != 0 ? -1.0f : 1.0f;
                    output.putFloat(groupScale * Iq2XXSGrid.value(gridIndex, lane) * sign);
                }
            }
        }
    }

    /**
     * GGML block_iq3_xxs layout: fp16 block scale followed by 96 bytes.
     * The first 64 payload bytes contain eight groups of eight grid indices;
     * the final 32 bytes pack each group's four sign codes and scale nibble.
     */
    private static void dequantizeIQ3XXSBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsOffset = base + 2;
        int scalesAndSignsOffset = qsOffset + 64;
        for (int group = 0; group < 8; group++) {
            int aux = (source[scalesAndSignsOffset + group * 4] & 0xff)
                    | ((source[scalesAndSignsOffset + group * 4 + 1] & 0xff) << 8)
                    | ((source[scalesAndSignsOffset + group * 4 + 2] & 0xff) << 16)
                    | ((source[scalesAndSignsOffset + group * 4 + 3] & 0xff) << 24);
            float groupScale = scale * (0.5f + ((aux >>> 28) & 0x0f)) * 0.5f;
            for (int pair = 0; pair < 4; pair++) {
                int signs = SafetensorsQuantizationSupport.decodeIQ3SSignMask((aux >>> (pair * 7)) & 0x7f);
                int firstGrid = source[qsOffset + group * 8 + pair * 2] & 0xff;
                int secondGrid = source[qsOffset + group * 8 + pair * 2 + 1] & 0xff;
                writeIQ3XXSGrid(firstGrid, signs, groupScale, output, 0);
                writeIQ3XXSGrid(secondGrid, signs, groupScale, output, 4);
            }
        }
    }

    private static void writeIQ3XXSGrid(
            int gridIndex, int signs, float scale, ByteBuffer output, int signOffset) {
        for (int lane = 0; lane < 4; lane++) {
            float sign = (signs & (1 << (signOffset + lane))) != 0 ? -1.0f : 1.0f;
            output.putFloat(scale * Iq3XXSGrid.value(gridIndex, lane) * sign);
        }
    }

    /**
     * GGML block_iq3_s layout: fp16 scale, 64 low grid-index bytes, eight high-index
     * bytes, 32 packed sign codes, and four bytes of paired four-bit group scales.
     * The canonical 512-entry grid is stored as little-endian packed bytes.
     */
    private static void dequantizeIQ3SBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int qsOffset = base + 2;
        int qhOffset = base + 66;
        int signsOffset = base + 74;
        int scalesOffset = base + 106;
        for (int pair = 0; pair < 4; pair++) {
            int packedScales = source[scalesOffset + pair] & 0xff;
            float firstScale = scale * (1 + 2 * (packedScales & 0x0f));
            float secondScale = scale * (1 + 2 * (packedScales >>> 4));
            int qhFirst = source[qhOffset + pair * 2] & 0xff;
            int qhSecond = source[qhOffset + pair * 2 + 1] & 0xff;
            writeIQ3SGridPair(source, qsOffset + pair * 16, qhFirst,
                    signsOffset + pair * 8, firstScale, output);
            writeIQ3SGridPair(source, qsOffset + pair * 16 + 8, qhSecond,
                    signsOffset + pair * 8 + 4, secondScale, output);
        }
    }

    private static void writeIQ3SGridPair(
            byte[] source, int qsOffset, int qh, int signsOffset, float scale, ByteBuffer output) {
        for (int lane = 0; lane < 4; lane++) {
            int firstIndex = (source[qsOffset + lane * 2] & 0xff)
                    | (((qh << (8 - 2 * lane)) & 0x100));
            int secondIndex = (source[qsOffset + lane * 2 + 1] & 0xff)
                    | (((qh << (7 - 2 * lane)) & 0x100));
            int signMask = SafetensorsQuantizationSupport.decodeIQ3SSignMask(source[signsOffset + lane] & 0x7f);
            for (int value = 0; value < 4; value++) {
                float sign = (signMask & (1 << value)) != 0 ? -1.0f : 1.0f;
                output.putFloat(scale * Iq3SGrid.value(firstIndex, value) * sign);
            }
            for (int value = 0; value < 4; value++) {
                float sign = (signMask & (1 << (value + 4))) != 0 ? -1.0f : 1.0f;
                output.putFloat(scale * Iq3SGrid.value(secondIndex, value) * sign);
            }
        }
    }

    private static int SafetensorsQuantizationSupport.decodeIQ3SSignMask(int encoded) {
        return encoded | ((Integer.bitCount(encoded) & 1) << 7);
    }

    /**
     * GGML block_iq4_nl layout: fp16 scale followed by sixteen packed nibble pairs.
     * The nonlinear codebook maps each nibble to a signed integer before scaling.
     */
    private static void dequantizeIQ4NLBlock(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int quantizedOffset = base + 2;
        for (int i = 0; i < 16; i++) {
            int packed = source[quantizedOffset + i] & 0xff;
            output.putFloat(scale * SafetensorsQuantizationSupport.IQ4_NL_VALUES[packed & 0x0f]);
        }
        for (int i = 0; i < 16; i++) {
            int packed = source[quantizedOffset + i] & 0xff;
            output.putFloat(scale * SafetensorsQuantizationSupport.IQ4_NL_VALUES[packed >>> 4]);
        }
    }

    /**
     * GGML block_iq4_xs layout: fp16 super-block scale, uint16 packed scale high bits,
     * four bytes of packed scale low nibbles, then 128 bytes of IQ4_NL codebook indices.
     * Each of the eight 32-value groups has a signed six-bit scale (stored with bias 32).
     */
    private static void dequantizeIQ4XSBlock(byte[] source, int base, ByteBuffer output) {
        float superBlockScale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int packedHighScales = (source[base + 2] & 0xff) | ((source[base + 3] & 0xff) << 8);
        int lowScalesOffset = base + 4;
        int quantizedOffset = base + 8;
        for (int group = 0; group < 8; group++) {
            int packedLow = source[lowScalesOffset + group / 2] & 0xff;
            int lowScale = (packedLow >>> (4 * (group & 1))) & 0x0f;
            int highScale = (packedHighScales >>> (2 * group)) & 0x03;
            int scale = lowScale | (highScale << 4);
            float groupScale = superBlockScale * (scale - 32);
            int groupQuantizedOffset = quantizedOffset + group * 16;
            for (int i = 0; i < 16; i++) {
                int packed = source[groupQuantizedOffset + i] & 0xff;
                output.putFloat(groupScale * SafetensorsQuantizationSupport.IQ4_NL_VALUES[packed & 0x0f]);
            }
            for (int i = 0; i < 16; i++) {
                int packed = source[groupQuantizedOffset + i] & 0xff;
                output.putFloat(groupScale * SafetensorsQuantizationSupport.IQ4_NL_VALUES[packed >>> 4]);
            }
        }
    }
}
