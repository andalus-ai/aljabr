package tech.kayys.aljabr.spi.tokenizer;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Loads Hugging Face tokenizer.json files whose model is WordPiece. */
public final class HuggingFaceWordPieceLoader {
    private final ObjectMapper mapper = new ObjectMapper()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

    public boolean supports(Path path) throws IOException {
        TokenizerJson json = mapper.readValue(path.toFile(), TokenizerJson.class);
        if (json.model == null || !"WordPiece".equalsIgnoreCase(json.model.type)
                || json.model.vocab == null || json.model.vocab.isEmpty()) {
            return false;
        }
        try {
            validatePipeline(json, path);
            return true;
        } catch (IOException unsupportedPipeline) {
            return false;
        }
    }

    public Tokenizer load(Path path) {
        try {
            TokenizerJson json = mapper.readValue(path.toFile(), TokenizerJson.class);
            if (json.model == null || !"WordPiece".equalsIgnoreCase(json.model.type)
                    || json.model.vocab == null || json.model.vocab.isEmpty()) {
                throw new IOException("tokenizer.json does not contain a WordPiece vocabulary: " + path);
            }
            validatePipeline(json, path);
            Map<String, Integer> vocabulary = new HashMap<>(json.model.vocab);
            Map<String, Integer> specialTokens = new HashMap<>();
            if (json.added_tokens != null) {
                for (TokenizerJson.AddedToken token : json.added_tokens) {
                    if (token.content == null) continue;
                    vocabulary.put(token.content, token.id);
                    if (token.special) specialTokens.put(token.content, token.id);
                }
            }
            String unknown = json.model.unk_token == null ? "[UNK]" : json.model.unk_token;
            Integer unknownId = vocabulary.get(unknown);
            if (unknownId == null) throw new IOException("WordPiece vocabulary is missing unk_token " + unknown);
            String prefix = json.model.continuing_subword_prefix == null
                    ? "##" : json.model.continuing_subword_prefix;
            boolean lowercase = json.normalizer == null || json.normalizer.lowercase == null
                    || json.normalizer.lowercase;
            // BertNormalizer defines strip_accents=null as "follow lowercase".
            boolean stripAccents = json.normalizer == null
                    || json.normalizer.strip_accents == null
                    ? lowercase : json.normalizer.strip_accents;
            boolean cleanText = json.normalizer == null || json.normalizer.clean_text == null
                    || json.normalizer.clean_text;
            boolean handleChineseChars = json.normalizer == null
                    || json.normalizer.handle_chinese_chars == null
                    || json.normalizer.handle_chinese_chars;
            int maxChars = json.model.max_input_chars_per_word > 0
                    ? json.model.max_input_chars_per_word : 100;
            return new WordPieceTokenizer(vocabulary, specialTokens, unknownId,
                    vocabulary.getOrDefault("[CLS]", -1), vocabulary.getOrDefault("[SEP]", -1),
                    vocabulary.getOrDefault("[PAD]", -1), prefix, lowercase, stripAccents,
                    cleanText, handleChineseChars, maxChars);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to load Hugging Face WordPiece tokenizer: " + path, e);
        }
    }

    private static void validatePipeline(TokenizerJson json, Path path) throws IOException {
        if (json.normalizer != null && json.normalizer.type != null
                && !"BertNormalizer".equalsIgnoreCase(json.normalizer.type)) {
            throw new IOException("Unsupported WordPiece normalizer '" + json.normalizer.type
                    + "' in " + path + "; expected BertNormalizer");
        }
        if (json.pre_tokenizer != null && json.pre_tokenizer.type != null
                && !"BertPreTokenizer".equalsIgnoreCase(json.pre_tokenizer.type)) {
            throw new IOException("Unsupported WordPiece pre-tokenizer '" + json.pre_tokenizer.type
                    + "' in " + path + "; expected BertPreTokenizer");
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    static final class TokenizerJson {
        public Model model;
        public Normalizer normalizer;
        public PreTokenizer pre_tokenizer;
        public List<AddedToken> added_tokens;

        @JsonIgnoreProperties(ignoreUnknown = true)
        static final class Model {
            public String type;
            public Map<String, Integer> vocab;
            public String unk_token;
            public String continuing_subword_prefix;
            public int max_input_chars_per_word;
        }

        @JsonIgnoreProperties(ignoreUnknown = true)
        static final class Normalizer {
            public String type;
            public Boolean lowercase;
            public Boolean strip_accents;
            public Boolean clean_text;
            public Boolean handle_chinese_chars;
        }

        @JsonIgnoreProperties(ignoreUnknown = true)
        static final class PreTokenizer {
            public String type;
        }

        @JsonIgnoreProperties(ignoreUnknown = true)
        static final class AddedToken {
            public int id;
            public String content;
            public boolean special;
        }
    }
}
