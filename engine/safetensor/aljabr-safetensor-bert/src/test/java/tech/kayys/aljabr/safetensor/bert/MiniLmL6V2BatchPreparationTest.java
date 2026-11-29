package tech.kayys.aljabr.safetensor.bert;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.bert.MiniLmL6V2;
import tech.kayys.aljabr.spi.tokenizer.DecodeOptions;
import tech.kayys.aljabr.spi.tokenizer.EncodeOptions;
import tech.kayys.aljabr.spi.tokenizer.Tokenizer;

class MiniLmL6V2BatchPreparationTest {
    @Test
    void padsEachRowAndBuildsMatchingAttentionMask() {
        MiniLmL6V2Bundle.TokenBatch batch = MiniLmL6V2Bundle.tokenizeBatch(
                List.of("short", "longer"), tokenizer());

        assertEquals(2, batch.batchSize());
        assertEquals(5, batch.sequenceLength());
        assertArrayEquals(new int[] {
                101, 10, 102, 0, 0,
                101, 11, 12, 13, 102
        }, batch.inputIds());
        assertArrayEquals(new int[] {
                1, 1, 1, 0, 0,
                1, 1, 1, 1, 1
        }, batch.attentionMask());
    }

    @Test
    void truncatesAtModelLimitAndPreservesSeparatorAsFinalToken() {
        MiniLmL6V2Bundle.TokenBatch batch = MiniLmL6V2Bundle.tokenizeBatch(
                List.of("long"), tokenizer());

        assertEquals(MiniLmL6V2.MAX_SEQUENCE_LENGTH, batch.sequenceLength());
        assertEquals(101, batch.inputIds()[0]);
        assertEquals(102, batch.inputIds()[MiniLmL6V2.MAX_SEQUENCE_LENGTH - 1]);
        assertEquals(1, batch.attentionMask()[MiniLmL6V2.MAX_SEQUENCE_LENGTH - 1]);
        assertEquals(MiniLmL6V2.MAX_SEQUENCE_LENGTH,
                java.util.Arrays.stream(batch.attentionMask()).sum());
    }

    @Test
    void emptyBatchHasNoSyntheticRowsOrSequence() {
        MiniLmL6V2Bundle.TokenBatch batch = MiniLmL6V2Bundle.tokenizeBatch(
                List.of(), tokenizer());

        assertEquals(0, batch.batchSize());
        assertEquals(0, batch.sequenceLength());
        assertArrayEquals(new int[0], batch.inputIds());
        assertArrayEquals(new int[0], batch.attentionMask());
    }

    private static Tokenizer tokenizer() {
        return new Tokenizer() {
            @Override
            public long[] encode(String text, EncodeOptions options) {
                if ("short".equals(text)) return new long[] {101, 10, 102};
                if ("longer".equals(text)) return new long[] {101, 11, 12, 13, 102};
                if ("long".equals(text)) {
                    long[] ids = new long[MiniLmL6V2.MAX_SEQUENCE_LENGTH + 20];
                    ids[0] = 101;
                    for (int i = 1; i < ids.length - 1; i++) ids[i] = 200 + i;
                    ids[ids.length - 1] = 102;
                    return ids;
                }
                return new long[] {101, 102};
            }

            @Override public String decode(long[] tokens, DecodeOptions options) { return ""; }
            @Override public int vocabSize() { return 30_522; }
            @Override public int bosTokenId() { return 101; }
            @Override public int eosTokenId() { return 102; }
            @Override public int padTokenId() { return 0; }
            @Override public int[] allStopTokenIds() { return new int[] {102}; }
        };
    }
}
