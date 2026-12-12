package tech.kayys.aljabr.svg;

/** Raised when an SVG document is malformed or exceeds configured parser limits. */
public final class SvgInspectionException extends IllegalArgumentException {
    public SvgInspectionException(String message) {
        super(message);
    }

    public SvgInspectionException(String message, Throwable cause) {
        super(message, cause);
    }
}
