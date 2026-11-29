package tech.kayys.aljabr.models;

/** Immutable policy describing whether and where spatial attention is applied within a UNet stage. */
public record UNetAttentionConfig(Integer heads, Placement placement) {
    public enum Placement { AFTER_EACH_RESIDUAL, AFTER_LAST_RESIDUAL, DISABLED }
    public UNetAttentionConfig {
        if (placement == null) placement = heads == null ? Placement.DISABLED : Placement.AFTER_EACH_RESIDUAL;
        if (placement == Placement.DISABLED) {
            if (heads != null) throw new IllegalArgumentException("disabled attention must not specify heads");
        } else if (heads == null || heads <= 0) {
            throw new IllegalArgumentException("enabled attention requires a positive head count");
        }
    }
    public static UNetAttentionConfig disabled() { return new UNetAttentionConfig(null, Placement.DISABLED); }
    public static UNetAttentionConfig afterEachResidual(int heads) { return new UNetAttentionConfig(heads, Placement.AFTER_EACH_RESIDUAL); }
    public static UNetAttentionConfig afterLastResidual(int heads) { return new UNetAttentionConfig(heads, Placement.AFTER_LAST_RESIDUAL); }
    public boolean enabled() { return placement != Placement.DISABLED; }
    public boolean appliesAfter(int index, int count) {
        if (index < 0 || count <= 0 || index >= count) throw new IllegalArgumentException("residual index must identify a block in the configured stage");
        return switch (placement) {
            case AFTER_EACH_RESIDUAL -> true;
            case AFTER_LAST_RESIDUAL -> index == count - 1;
            case DISABLED -> false;
        };
    }
}