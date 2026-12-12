package tech.kayys.aljabr.svg.jsvg;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import org.junit.jupiter.api.Test;

class JsvgRendererTest {
    @Test
    void rendersSimpleSvgIntoCallerOwnedGraphics() {
        byte[] source = """
                <svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                  <rect x="2" y="2" width="28" height="28" fill="#336699"/>
                </svg>
                """.getBytes(StandardCharsets.UTF_8);
        BufferedImage image = new BufferedImage(32, 32, BufferedImage.TYPE_INT_ARGB);
        Graphics2D graphics = image.createGraphics();
        try {
            assertDoesNotThrow(() -> new JsvgRenderer().render(source, graphics, 32, 32));
        } finally {
            graphics.dispose();
        }
    }

    @Test
    void refusesActiveSvgContent() {
        byte[] source = """
                <svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>
                """.getBytes(StandardCharsets.UTF_8);
        BufferedImage image = new BufferedImage(8, 8, BufferedImage.TYPE_INT_ARGB);
        Graphics2D graphics = image.createGraphics();
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> new JsvgRenderer().render(source, graphics, 8, 8));
        } finally {
            graphics.dispose();
        }
    }
}
