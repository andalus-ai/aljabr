package tech.kayys.aljabr.dataframe;

import java.io.IOException;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class CsvDataFrameIOTest {

    @Test
    void parsesTypedColumnsQuotesAndNulls() {
        String csv = "name,count,score,active\n"
                + "\"Alice, A.\",10,3.5,true\n"
                + "\"Bob \"\"B\"\"\",20,,false\n"
                + "Charlie,,1.25,\n";
        DataFrame df = CsvDataFrameIO.parse(csv);
        assertEquals(3, df.rowCount());
        assertEquals(DataType.STRING, df.column("name").dataType());
        assertEquals(DataType.INT64, df.column("count").dataType());
        assertEquals(DataType.FLOAT64, df.column("score").dataType());
        assertEquals(DataType.BOOLEAN, df.column("active").dataType());

        assertEquals("Alice, A.", df.column("name").get(0));
        assertEquals("Bob \"B\"", df.column("name").get(1));
        assertEquals(10L, df.column("count").get(0));
        assertTrue(df.column("count").isNull(2));
        assertTrue(df.column("score").isNull(1));
        assertEquals(true, df.column("active").get(0));
        assertTrue(df.column("active").isNull(2));
    }

    @Test
    void roundTripsThroughFile(@TempDir Path dir) throws IOException {
        DataFrame original = DataFrame.of(
                Series.of("label", "hello, world", "quote \"test\""),
                Series.of("id", 1L, 2L),
                Series.of("val", 1.5, -2.25),
                Series.of("flag", true, false));
        Path file = dir.resolve("sample.csv");
        CsvDataFrameIO.write(original, file);
        DataFrame loaded = CsvDataFrameIO.read(file);

        assertEquals(original.columnNames(), loaded.columnNames());
        assertEquals(original.rowCount(), loaded.rowCount());
        for (String col : original.columnNames()) {
            assertEquals(original.column(col).dataType(), loaded.column(col).dataType());
            for (int r = 0; r < original.rowCount(); r++) {
                assertEquals(original.column(col).get(r), loaded.column(col).get(r));
            }
        }
    }

    @Test
    void rejectsMalformedRowWidthAndUnterminatedQuote() {
        assertThrows(IllegalArgumentException.class, () -> CsvDataFrameIO.parse("a,b\n1,2,3\n"));
        assertThrows(IllegalArgumentException.class, () -> CsvDataFrameIO.parse("a,b\n\"oops,2\n"));
    }
}
