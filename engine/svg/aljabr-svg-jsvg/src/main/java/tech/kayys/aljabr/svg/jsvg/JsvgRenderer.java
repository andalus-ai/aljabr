package tech.kayys.aljabr.svg.jsvg;

import com.github.weisj.jsvg.SVGDocument;
import com.github.weisj.jsvg.parser.LoaderContext;
import com.github.weisj.jsvg.parser.SVGLoader;
import com.github.weisj.jsvg.view.ViewBox;
import java.awt.Graphics2D;
import java.io.ByteArrayInputStream;
import java.util.Objects;
import tech.kayys.aljabr.svg.SvgInspection;
import tech.kayys.aljabr.svg.SvgInspector;

/**
 * Optional static SVG renderer backed by JSVG.
 *
 * <p>This adapter accepts only documents that pass Aljabr's restricted SVG
 * inspection profile. It does not execute scripts, load remote resources or
 * evaluate Qwen CodeAudio. Rendering is static; animation and audio playback
 * remain responsibilities of downstream presentation components.</p>
 */
public final class JsvgRenderer {
    private final SvgInspector inspector;

    public JsvgRenderer() {
        this(new SvgInspector());
    }

    public JsvgRenderer(SvgInspector inspector) {
        this.inspector = Objects.requireNonNull(inspector, "inspector");
    }

    public void render(byte[] svgSource, Graphics2D graphics, int width, int height) {
        Objects.requireNonNull(svgSource, "svgSource");
        Objects.requireNonNull(graphics, "graphics");
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("Render dimensions must be positive");
        }

        SvgInspection inspection = inspector.inspect(svgSource);
        if (!inspection.isSafeForRestrictedRendering()) {
            throw new IllegalArgumentException(
                    "SVG contains active or external content: " + inspection.securityFindings());
        }

        // SVGLoader is intentionally created per call; JSVG does not guarantee
        // that loader instances are thread-safe.
        SVGLoader loader = new SVGLoader();
        SVGDocument document = loader.load(
                new ByteArrayInputStream(svgSource), null, LoaderContext.createDefault());
        if (document == null) {
            throw new IllegalArgumentException("JSVG could not parse the inspected SVG document");
        }
        document.render(null, graphics, new ViewBox(width, height));
    }
}
