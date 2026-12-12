package tech.kayys.aljabr.svg;

import java.util.List;

/**
 * Immutable structural summary of an SVG document.
 *
 * <p>The original source is deliberately not normalized or rewritten. This
 * summary reports structure and security findings; it is not a rendering DOM.</p>
 */
public record SvgInspection(
        int elementCount,
        int pathCount,
        int textElementCount,
        int gradientCount,
        int animationElementCount,
        int cosineFrameCount,
        int bandCount,
        int maximumDepth,
        String width,
        String height,
        String viewBox,
        List<String> elementNames,
        List<String> securityFindings,
        List<SvgAnimation> animations) {

    public SvgInspection {
        elementNames = List.copyOf(elementNames);
        securityFindings = List.copyOf(securityFindings);
        animations = List.copyOf(animations);
    }

    public boolean isSafeForRestrictedRendering() {
        return securityFindings.isEmpty();
    }
}
