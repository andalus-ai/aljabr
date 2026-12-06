package tech.kayys.aljabr.gguf.loader;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.gguf.core.GgufMetaType;
import tech.kayys.aljabr.gguf.core.GgufMetaValue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
<<<<<<< HEAD
=======
import java.nio.charset.StandardCharsets;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Pure Java GGUF parser. Extracts model structure and metadata.
 * @author bhangun
 */
public final class GGUFParser {

<<<<<<< HEAD
    public GGUFModel parse(MemorySegment seg, Arena arena) {
=======
    private static final int DEFAULT_ALIGNMENT = 32;
    private static final int MAX_TENSOR_DIMENSIONS = 4;

    public GGUFModel parse(MemorySegment seg, Arena arena) {
        if (seg == null) {
            throw new NullPointerException("seg");
        }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        GGUFReader.Cursor c = new GGUFReader.Cursor(seg);

        // 1. Header
        byte[] magic = new byte[4];
<<<<<<< HEAD
        for (int i = 0; i < 4; i++) magic[i] = c.i8();
        if (!new String(magic).equals("GGUF")) {
=======
        for (int i = 0; i < magic.length; i++) magic[i] = c.i8();
        if (!"GGUF".equals(new String(magic, StandardCharsets.US_ASCII))) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            throw new IllegalArgumentException("Not a valid GGUF file");
        }

        int version = c.i32();
<<<<<<< HEAD
        long nTensors = c.i64();
        long nKv = c.i64();
=======
        if (version < 1 || version > 3) {
            throw new UnsupportedOperationException("Unsupported GGUF version: " + version);
        }
        long nTensors = c.i64();
        long nKv = c.i64();
        validateCount("tensor", nTensors, c.remainingBytes() / 32);
        validateCount("metadata", nKv, c.remainingBytes() / 13);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

        // 2. Metadata KV
        Map<String, Object> metadata = new HashMap<>();
        Map<String, GgufMetaValue> typedMetadata = new HashMap<>();
<<<<<<< HEAD
        for (int i = 0; i < nKv; i++) {
=======
        for (long i = 0; i < nKv; i++) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            String key = c.str();
            int typeId = c.i32();
            GgufMetaValue value = readTypedValue(c, typeId);
            typedMetadata.put(key, value);
            metadata.put(key, toLegacyValue(value));
        }

        // 3. Tensor Info
        List<GGUFTensorInfo> tensors = new ArrayList<>();
<<<<<<< HEAD
        for (int i = 0; i < nTensors; i++) {
            String name = c.str();
            int nDims = c.i32();
            long[] shape = new long[nDims];
            long numElements = 1;
            for (int d = 0; d < nDims; d++) {
                shape[d] = c.i64();
                numElements *= shape[d];
            }
            int typeId = c.i32();
            long offset = c.i64();
            long size = calculateTensorSize(numElements, typeId);
            GGUFTensorInfo info = new GGUFTensorInfo(name, shape, typeId, offset, size);
            tensors.add(info);
        }

        // Alignment - GGUF usually aligns data to 32 bytes by default
        int alignment = ((Number) metadata.getOrDefault("general.alignment", 32)).intValue();
        long pos = c.position();
        long padding = (alignment - (pos % alignment)) % alignment;
        long dataStart = pos + padding;
=======
        for (long i = 0; i < nTensors; i++) {
            String name = c.str();
            int nDims = c.i32();
            if (nDims < 1 || nDims > MAX_TENSOR_DIMENSIONS) {
                throw new IllegalArgumentException(
                        "Invalid GGUF tensor dimension count for '" + name + "': " + nDims);
            }
            long[] shape = new long[nDims];
            long numElements = 1;
            for (int d = 0; d < nDims; d++) {
                long dimension = c.i64();
                if (dimension <= 0) {
                    throw new IllegalArgumentException(
                            "Invalid GGUF tensor dimension for '" + name + "': " + dimension);
                }
                shape[d] = dimension;
                try {
                    numElements = Math.multiplyExact(numElements, dimension);
                } catch (ArithmeticException exception) {
                    throw new IllegalArgumentException(
                            "GGUF tensor element count overflows for '" + name + "'", exception);
                }
            }
            int typeId = c.i32();
            long offset = c.i64();
            if (offset < 0) {
                throw new IllegalArgumentException("Negative GGUF tensor data offset for '" + name + "'");
            }
            long size = calculateTensorSize(numElements, typeId);
            tensors.add(new GGUFTensorInfo(name, shape, typeId, offset, size));
        }

        int alignment = readAlignment(metadata);
        long pos = c.position();
        long padding = (alignment - (pos % alignment)) % alignment;
        final long dataStart;
        try {
            dataStart = Math.addExact(pos, padding);
        } catch (ArithmeticException exception) {
            throw new IllegalArgumentException("GGUF tensor data start overflows", exception);
        }
        if (dataStart > seg.byteSize()) {
            throw new IllegalArgumentException("GGUF tensor data section starts beyond end of file");
        }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

        return new GGUFModel(version, metadata, typedMetadata, tensors, dataStart, seg, arena);
    }

<<<<<<< HEAD
=======
    private static void validateCount(String label, long count, long maximumFromFileSize) {
        if (count < 0 || count > Integer.MAX_VALUE || count > maximumFromFileSize) {
            throw new IllegalArgumentException("Invalid GGUF " + label + " count: " + count);
        }
    }

    private static int readAlignment(Map<String, Object> metadata) {
        Object raw = metadata.getOrDefault("general.alignment", DEFAULT_ALIGNMENT);
        if (!(raw instanceof Number number)) {
            throw new IllegalArgumentException("GGUF general.alignment must be an integer");
        }
        long alignment = number.longValue();
        if (!Double.isFinite(number.doubleValue()) || number.doubleValue() != (double) alignment
                || alignment <= 0 || alignment > Integer.MAX_VALUE
                || (alignment & (alignment - 1)) != 0) {
            throw new IllegalArgumentException(
                    "GGUF general.alignment must be a positive power of two: " + alignment);
        }
        return (int) alignment;
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    private GgufMetaValue readTypedValue(GGUFReader.Cursor c, int typeId) {
        return switch (GgufMetaType.fromId(typeId)) {
            case UINT8 -> new GgufMetaValue.UInt8Val((short) (c.i8() & 0xff));
            case INT8 -> new GgufMetaValue.Int8Val(c.i8());
            case UINT16 -> new GgufMetaValue.UInt16Val(c.u16());
            case INT16 -> new GgufMetaValue.Int16Val(c.i16());
            case UINT32 -> new GgufMetaValue.UInt32Val(c.u32());
            case INT32 -> new GgufMetaValue.Int32Val(c.i32());
            case FLOAT32 -> new GgufMetaValue.Float32Val(c.f32());
            case BOOL -> new GgufMetaValue.BoolVal(c.i8() != 0);
            case STRING -> new GgufMetaValue.StringVal(c.str());
            case ARRAY -> readArray(c);
            case UINT64 -> new GgufMetaValue.UInt64Val(c.i64());
            case INT64 -> new GgufMetaValue.Int64Val(c.i64());
            case FLOAT64 -> new GgufMetaValue.Float64Val(c.f64());
        };
    }

    private GgufMetaValue.ArrayVal readArray(GGUFReader.Cursor c) {
        GgufMetaType elementType = GgufMetaType.fromId(c.i32());
        if (elementType == GgufMetaType.ARRAY) {
            throw new UnsupportedOperationException("Nested GGUF metadata arrays are not supported");
        }
        long length = c.i64();
<<<<<<< HEAD
        if (length < 0 || length > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Invalid GGUF metadata array length: " + length);
        }
        List<GgufMetaValue> values = new ArrayList<>((int) length);
        for (int i = 0; i < length; i++) {
=======
        long minimumBytesPerElement = elementType == GgufMetaType.STRING ? 8 : 1;
        if (length < 0 || length > Integer.MAX_VALUE
                || length > c.remainingBytes() / minimumBytesPerElement) {
            throw new IllegalArgumentException("Invalid GGUF metadata array length: " + length);
        }
        List<GgufMetaValue> values = new ArrayList<>();
        for (long i = 0; i < length; i++) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            values.add(readTypedValue(c, elementType.id));
        }
        return new GgufMetaValue.ArrayVal(elementType, values);
    }

    private Object toLegacyValue(GgufMetaValue value) {
        return switch (value) {
            case GgufMetaValue.UInt8Val v -> (int) v.value();
            case GgufMetaValue.Int8Val v -> (int) v.value();
            case GgufMetaValue.UInt16Val v -> v.value();
            case GgufMetaValue.Int16Val v -> (int) v.value();
            case GgufMetaValue.UInt32Val v -> v.value();
            case GgufMetaValue.Int32Val v -> v.value();
            case GgufMetaValue.Float32Val v -> v.value();
            case GgufMetaValue.BoolVal v -> v.value();
            case GgufMetaValue.StringVal v -> v.value();
            case GgufMetaValue.UInt64Val v -> v.value();
            case GgufMetaValue.Int64Val v -> v.value();
            case GgufMetaValue.Float64Val v -> v.value();
            case GgufMetaValue.ArrayVal v -> v.elements().stream()
                    .map(this::toLegacyValue).toList();
        };
    }

    private long calculateTensorSize(long numElements, int typeId) {
        try {
            return GgmlType.fromId(typeId).bytesFor(numElements);
        } catch (IllegalArgumentException exception) {
            throw new UnsupportedOperationException(
                    "Unsupported or misaligned GGUF tensor type " + typeId
                            + " with " + numElements + " element(s)",
                    exception);
        }
    }
}
