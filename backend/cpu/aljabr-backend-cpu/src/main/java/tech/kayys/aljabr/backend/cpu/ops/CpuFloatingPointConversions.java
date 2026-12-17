package tech.kayys.aljabr.backend.cpu.ops;

/**
 * Bit-exact storage conversions for the IEEE binary16 and bfloat16 formats.
 *
 * <p>These helpers convert individual values only. Accumulation and arithmetic
 * remain the responsibility of the consuming kernel.</p>
 */
public final class CpuFloatingPointConversions {

    private CpuFloatingPointConversions() {
    }

    public static short toFloat16(float value) {
        int bits = Float.floatToRawIntBits(value);
        int sign = (bits >>> 16) & 0x8000;
        int exponent = (bits >>> 23) & 0xff;
        int mantissa = bits & 0x7fffff;

        if (exponent == 0xff) {
            if (mantissa == 0) {
                return (short) (sign | 0x7c00);
            }
            int payload = mantissa >>> 13;
            return (short) (sign | 0x7c00 | payload | 0x0200);
        }

        int halfExponent = exponent - 127 + 15;
        if (halfExponent >= 31) {
            return (short) (sign | 0x7c00);
        }
        if (halfExponent <= 0) {
            if (halfExponent < -10) {
                return (short) sign;
            }
            mantissa |= 0x800000;
            int shift = 14 - halfExponent;
            int rounding = (1 << (shift - 1)) - 1 + ((mantissa >>> shift) & 1);
            return (short) (sign | ((mantissa + rounding) >>> shift));
        }

        int rounding = 0x0fff + ((mantissa >>> 13) & 1);
        int rounded = mantissa + rounding;
        if ((rounded & 0x800000) != 0) {
            rounded = 0;
            halfExponent++;
            if (halfExponent >= 31) {
                return (short) (sign | 0x7c00);
            }
        }
        return (short) (sign | (halfExponent << 10) | (rounded >>> 13));
    }

    public static float fromFloat16(short value) {
        int bits = value & 0xffff;
        int sign = (bits & 0x8000) << 16;
        int exponent = (bits >>> 10) & 0x1f;
        int mantissa = bits & 0x03ff;
        int floatBits;

        if (exponent == 0) {
            if (mantissa == 0) {
                floatBits = sign;
            } else {
                int adjustedExponent = -14;
                while ((mantissa & 0x0400) == 0) {
                    mantissa <<= 1;
                    adjustedExponent--;
                }
                mantissa &= 0x03ff;
                floatBits = sign | ((adjustedExponent + 127) << 23) | (mantissa << 13);
            }
        } else if (exponent == 0x1f) {
            floatBits = sign | 0x7f800000 | (mantissa << 13);
        } else {
            floatBits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
        }
        return Float.intBitsToFloat(floatBits);
    }

    public static short toBFloat16(float value) {
        int bits = Float.floatToRawIntBits(value);
        int exponent = bits & 0x7f800000;
        int mantissa = bits & 0x007fffff;
        if (exponent == 0x7f800000 && mantissa != 0) {
            return (short) ((bits >>> 16) | 0x0040);
        }
        int roundingBias = 0x7fff + ((bits >>> 16) & 1);
        return (short) ((bits + roundingBias) >>> 16);
    }

    public static float fromBFloat16(short value) {
        return Float.intBitsToFloat((value & 0xffff) << 16);
    }
}
