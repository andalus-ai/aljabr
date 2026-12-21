package tech.kayys.aljabr.dataframe;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Shared null-safe row-key construction for grouping and distinct operations. */
final class RowKey {
    private RowKey() {}

    static List<Object> of(DataFrame frame, String[] columns, int row) {
        List<Object> values = new ArrayList<>(columns.length);
        for (String column : columns) values.add(ValueSemantics.keyValue(frame.column(column).get(row)));
        return Collections.unmodifiableList(values);
    }
}
