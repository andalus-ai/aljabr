package tech.kayys.aljabr.metal.binding;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MetalLibraryDiscoveryTest {
    @Test
    void rejectsNativeLibrariesFromPreviousProjectNames() {
        assertTrue(MetalLibraryDiscovery.isLegacyLibraryName(
                Path.of("/tmp/libalkhawarizm_metal.dylib")));
        assertTrue(MetalLibraryDiscovery.isLegacyLibraryName(
                Path.of("/tmp/libaqli_metal.dylib")));
        assertFalse(MetalLibraryDiscovery.isLegacyLibraryName(
                Path.of("/tmp/libaljabr_metal.dylib")));
    }
    @Test
    void discoversBridgeInCurrentGradleModuleBuildOutput(@TempDir Path moduleDirectory) throws IOException {
        Path library = moduleDirectory.resolve("target/native/darwin-aarch64/libaljabr_metal.dylib");
        Files.createDirectories(library.getParent());
        Files.createFile(library);

        assertEquals(library, MetalLibraryDiscovery.findLocalBuildLibrary(moduleDirectory));
    }

}
