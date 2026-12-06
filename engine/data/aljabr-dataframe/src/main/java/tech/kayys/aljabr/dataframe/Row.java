package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Read-only view of one row; values remain owned by the source frame. */
public final class Row {
    private final DataFrame frame; private final int index;
    Row(DataFrame frame,int index){this.frame=Objects.requireNonNull(frame);this.index=index;}
    public int index(){return index;} public Object get(String name){return frame.column(name).get(index);}
    public boolean isNull(String name){return frame.column(name).isNull(index);}
}
