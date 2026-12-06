package tech.kayys.aljabr.dataframe;

/** Immutable typed column storage; primitive implementations retain primitive arrays. */
public interface Column {
    DataType dataType();
    int size();
    boolean isNull(int index);
    Object getObject(int index);
    Column take(int[] indices);
}
