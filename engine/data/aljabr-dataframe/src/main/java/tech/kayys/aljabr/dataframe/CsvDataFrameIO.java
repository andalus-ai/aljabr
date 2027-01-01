package tech.kayys.aljabr.dataframe;

import java.io.IOException;
import java.io.Reader;
import java.io.StringReader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Objects;

/**
 * Zero-dependency RFC 4180 CSV reader and writer for {@link DataFrame}.
 *
 * <p>Supports quoted fields, escaped quotes ({@code ""}), embedded commas and
 * newlines, empty/null cells, header validation, and deterministic column-type
 * inference ({@code BOOLEAN} &rarr; {@code INT64} &rarr; {@code FLOAT64} &rarr;
 * {@code STRING}).</p>
 */
public final class CsvDataFrameIO {
    private CsvDataFrameIO() {}

    /** Reads a UTF-8 CSV file with a header row. */
    public static DataFrame read(Path path) throws IOException {
        return read(path, ',');
    }

    /** Reads a UTF-8 delimited file with a header row. */
    public static DataFrame read(Path path, char delimiter) throws IOException {
        Objects.requireNonNull(path, "path");
        try (Reader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            return read(reader, delimiter);
        }
    }

    /** Parses CSV text with a header row. */
    public static DataFrame parse(String csv) {
        return parse(csv, ',');
    }

    /** Parses delimited text with a header row. */
    public static DataFrame parse(String csv, char delimiter) {
        Objects.requireNonNull(csv, "csv");
        try {
            return read(new StringReader(csv), delimiter);
        } catch (IOException e) {
            throw new IllegalStateException("Unexpected I/O error reading CSV string", e);
        }
    }

    /** Reads a CSV stream with a header row. */
    public static DataFrame read(Reader reader, char delimiter) throws IOException {
        Objects.requireNonNull(reader, "reader");
        if (delimiter == '"' || delimiter == '\r' || delimiter == '\n') {
            throw new IllegalArgumentException("Invalid CSV delimiter: " + delimiter);
        }
        List<List<String>> records = parseRecords(reader, delimiter);
        if (records.isEmpty()) {
            return DataFrame.empty();
        }
        List<String> headers = records.get(0);
        int colCount = headers.size();
        for (int c = 0; c < colCount; c++) {
            String name = headers.get(c);
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("CSV header name must not be blank at column " + c);
            }
        }
        int rowCount = records.size() - 1;
        String[][] columns = new String[colCount][rowCount];
        for (int r = 0; r < rowCount; r++) {
            List<String> row = records.get(r + 1);
            if (row.size() != colCount) {
                throw new IllegalArgumentException(
                        "CSV row " + (r + 2) + " has " + row.size() + " fields; expected " + colCount);
            }
            for (int c = 0; c < colCount; c++) {
                columns[c][r] = row.get(c);
            }
        }
        Series[] series = new Series[colCount];
        for (int c = 0; c < colCount; c++) {
            series[c] = inferSeries(headers.get(c), columns[c]);
        }
        return DataFrame.of(series);
    }

    /** Writes a {@link DataFrame} as UTF-8 RFC 4180 CSV with a header row. */
    public static void write(DataFrame frame, Path path) throws IOException {
        write(frame, path, ',');
    }

    /** Writes a {@link DataFrame} as UTF-8 delimited text with a header row. */
    public static void write(DataFrame frame, Path path, char delimiter) throws IOException {
        Objects.requireNonNull(frame, "frame");
        Objects.requireNonNull(path, "path");
        try (Writer writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            write(frame, writer, delimiter);
        }
    }

    /** Formats a {@link DataFrame} as an RFC 4180 CSV string. */
    public static String format(DataFrame frame) {
        return format(frame, ',');
    }

    /** Formats a {@link DataFrame} as a delimited string. */
    public static String format(DataFrame frame, char delimiter) {
        Objects.requireNonNull(frame, "frame");
        StringBuilder out = new StringBuilder();
        try {
            write(frame, new Writer() {
                @Override public void write(char[] cbuf, int off, int len) { out.append(cbuf, off, len); }
                @Override public void write(String str) { out.append(str); }
                @Override public void flush() {}
                @Override public void close() {}
            }, delimiter);
        } catch (IOException e) {
            throw new IllegalStateException("Unexpected I/O error formatting CSV", e);
        }
        return out.toString();
    }

    /** Writes a {@link DataFrame} to the supplied {@link Writer}. */
    public static void write(DataFrame frame, Writer writer, char delimiter) throws IOException {
        Objects.requireNonNull(frame, "frame");
        Objects.requireNonNull(writer, "writer");
        if (delimiter == '"' || delimiter == '\r' || delimiter == '\n') {
            throw new IllegalArgumentException("Invalid CSV delimiter: " + delimiter);
        }
        List<String> names = frame.columnNames();
        if (names.isEmpty()) {
            return;
        }
        for (int c = 0; c < names.size(); c++) {
            if (c > 0) writer.write(delimiter);
            writer.write(escape(names.get(c), delimiter));
        }
        writer.write('\n');

        int rows = frame.rowCount();
        Series[] cols = new Series[names.size()];
        for (int c = 0; c < names.size(); c++) {
            cols[c] = frame.column(names.get(c));
        }
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols.length; c++) {
                if (c > 0) writer.write(delimiter);
                if (!cols[c].isNull(r)) {
                    writer.write(escape(String.valueOf(cols[c].get(r)), delimiter));
                }
            }
            writer.write('\n');
        }
    }

    private static Series inferSeries(String name, String[] raw) {
        int n = raw.length;
        if (n == 0) {
            return Series.of(name, new String[0]);
        }
        boolean anyNonEmpty = false;
        boolean canBool = true;
        boolean canLong = true;
        boolean canDouble = true;

        for (String cell : raw) {
            if (cell == null || cell.isEmpty()) {
                continue;
            }
            anyNonEmpty = true;
            if (canBool && !isBooleanLiteral(cell)) {
                canBool = false;
            }
            if (canLong && !isLongLiteral(cell)) {
                canLong = false;
            }
            if (canDouble && !isDoubleLiteral(cell)) {
                canDouble = false;
            }
        }

        if (!anyNonEmpty) {
            return new Series(name, StringColumn.of(emptyToNull(raw)));
        }
        if (canBool) {
            Boolean[] values = new Boolean[n];
            for (int i = 0; i < n; i++) {
                if (raw[i] != null && !raw[i].isEmpty()) {
                    values[i] = Boolean.parseBoolean(raw[i]);
                }
            }
            return new Series(name, BooleanColumn.nullable(values));
        }
        if (canLong) {
            long[] values = new long[n];
            BitSet nulls = new BitSet(n);
            for (int i = 0; i < n; i++) {
                if (raw[i] == null || raw[i].isEmpty()) {
                    nulls.set(i);
                } else {
                    values[i] = Long.parseLong(raw[i]);
                }
            }
            return new Series(name, LongColumn.nullable(values, nulls));
        }
        if (canDouble) {
            double[] values = new double[n];
            BitSet nulls = new BitSet(n);
            for (int i = 0; i < n; i++) {
                if (raw[i] == null || raw[i].isEmpty()) {
                    nulls.set(i);
                } else {
                    values[i] = Double.parseDouble(raw[i]);
                }
            }
            return new Series(name, DoubleColumn.nullable(values, nulls));
        }
        return new Series(name, StringColumn.of(emptyToNull(raw)));
    }

    private static String[] emptyToNull(String[] raw) {
        String[] out = new String[raw.length];
        for (int i = 0; i < raw.length; i++) {
            out[i] = (raw[i] == null || raw[i].isEmpty()) ? null : raw[i];
        }
        return out;
    }

    private static boolean isBooleanLiteral(String s) {
        return s.equalsIgnoreCase("true") || s.equalsIgnoreCase("false");
    }

    private static boolean isLongLiteral(String s) {
        try {
            Long.parseLong(s);
            return true;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    private static boolean isDoubleLiteral(String s) {
        try {
            double v = Double.parseDouble(s);
            return !Double.isNaN(v) || s.equals("NaN");
        } catch (NumberFormatException e) {
            return false;
        }
    }

    private static String escape(String value, char delimiter) {
        boolean quote = value.indexOf(delimiter) >= 0
                || value.indexOf('"') >= 0
                || value.indexOf('\n') >= 0
                || value.indexOf('\r') >= 0;
        if (!quote) {
            return value;
        }
        return "\"" + value.replace("\"", "\"\"") + "\"";
    }

    private static List<List<String>> parseRecords(Reader reader, char delimiter) throws IOException {
        Reader buffered = reader.markSupported() ? reader : new java.io.BufferedReader(reader);
        List<List<String>> records = new ArrayList<>();
        List<String> row = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        boolean inQuotes = false;
        boolean fieldHasContent = false;
        int ch;
        while ((ch = buffered.read()) != -1) {
            if (inQuotes) {
                if (ch == '"') {
                    buffered.mark(1);
                    int next = buffered.read();
                    if (next == '"') {
                        field.append('"');
                    } else {
                        inQuotes = false;
                        if (next != -1) {
                            buffered.reset();
                        }
                    }
                } else {
                    field.append((char) ch);
                }
            } else if (ch == '"' && field.length() == 0 && !fieldHasContent) {
                inQuotes = true;
                fieldHasContent = true;
            } else if (ch == delimiter) {
                row.add(field.toString());
                field.setLength(0);
                fieldHasContent = false;
            } else if (ch == '\r') {
                buffered.mark(1);
                int next = buffered.read();
                if (next != '\n' && next != -1) {
                    buffered.reset();
                }
                row.add(field.toString());
                field.setLength(0);
                records.add(row);
                row = new ArrayList<>();
                fieldHasContent = false;
            } else if (ch == '\n') {
                row.add(field.toString());
                field.setLength(0);
                records.add(row);
                row = new ArrayList<>();
                fieldHasContent = false;
            } else {
                field.append((char) ch);
                fieldHasContent = true;
            }
        }
        if (inQuotes) {
            throw new IllegalArgumentException("Unterminated quoted field in CSV input");
        }
        if (fieldHasContent || !row.isEmpty()) {
            row.add(field.toString());
            records.add(row);
        }
        return records;
    }
}
