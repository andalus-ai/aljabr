package tech.kayys.aljabr.models.qwen3asr.decoder;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.models.qwen.decoder.Qwen3DecoderLayer;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

import static org.junit.jupiter.api.Assertions.assertEquals;

class Qwen3AsrDecoderLayerFactoryTest {

    @Test
    void mapsPublishedAsrTextConfigurationToSharedQwen3Layer() {
        Qwen3DecoderLayer.Config config =
                Qwen3AsrDecoderLayerFactory.decoderConfig(Qwen3AsrConfig.qwen3Asr17B());

        assertEquals(2048, config.hiddenSize());
        assertEquals(6144, config.intermediateSize());
        assertEquals(16, config.queryHeads());
        assertEquals(8, config.keyValueHeads());
        assertEquals(128, config.headDimension());
        assertEquals(65_536, config.maxPositionEmbeddings());
        assertEquals(1.0e-6f, config.rmsNormEpsilon(), 1.0e-12f);
        assertEquals(1.0e6f, config.ropeTheta(), 1.0f);
    }
}
