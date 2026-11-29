package tech.kayys.aljabr.spi.compute;

/** Observable lifecycle states for one accepted compute operation. */
public enum ExecutionState {
    SUBMITTED,
    RUNNING,
    SUCCEEDED,
    FAILED,
    CANCELLED;

    public boolean isTerminal() {
        return this == SUCCEEDED || this == FAILED || this == CANCELLED;
    }
}
