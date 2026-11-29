package tech.kayys.aljabr.spi.tokenizer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URISyntaxException;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * Verifies real token IDs from the pinned all-MiniLM-L6-v2 vocabulary using
 * the supported Hugging Face BERT/WordPiece pipeline.
 */
class MiniLmWordPieceConformanceTest {
    private static final String FIXTURE = "/minilm/all-minilm-l6-v2-tokenizer-fixture.json";

    @Test
    void matchesPinnedVocabularyIdsForCasePunctuationAndAccentNormalization()
            throws Exception {
        Path tokenizerJson = fixturePath();
        HuggingFaceWordPieceLoader loader = new HuggingFaceWordPieceLoader();

        assertTrue(loader.supports(tokenizerJson));
        Tokenizer tokenizer = loader.load(tokenizerJson);

        assertArrayEquals(new long[] {101, 3406, 3898, 999, 102},
                tokenizer.encode("HAPPY dog!", new EncodeOptions().addBos(true).addEos(true)));
        assertArrayEquals(new long[] {7667},
                tokenizer.encode("Café", EncodeOptions.defaultOptions()));
    }

    private static Path fixturePath() throws URISyntaxException {
        return Path.of(MiniLmWordPieceConformanceTest.class
                .getResource(FIXTURE).toURI());
    }
}
