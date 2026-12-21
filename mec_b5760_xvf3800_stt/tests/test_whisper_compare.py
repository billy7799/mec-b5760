import unittest
from types import SimpleNamespace

import numpy as np

from benchmark import edit_distance, normalize
from whisper_engine import EOT, LANGUAGES, WhisperEngine, log_mel


class WhisperTests(unittest.TestCase):
    def test_multibyte_tokens_are_joined_before_utf8_decoding(self):
        engine = WhisperEngine.__new__(WhisperEngine)
        engine.vocab = {3: b"\xed\x95", 4: b"\x9c"}
        generated = iter((3, 4, EOT))
        received = []

        def decode(tokens, features):
            received.append(tokens.copy())
            logits = np.zeros((1, 12, 51865), dtype=np.float32)
            logits[0, -1, 50364] = 10  # Timestamp token is masked.
            logits[0, -1, next(generated)] = 2
            return logits

        engine.decoder = SimpleNamespace(run=decode)
        self.assertEqual(engine.decode(None, LANGUAGES["ko"]), "한")
        self.assertEqual(received[0][0, -3], 50264)
        self.assertTrue(all(tokens.shape == (1, 12) for tokens in received))

    def test_mel_shape_and_padding_match_model(self):
        result = log_mel(np.ones(1600, dtype=np.float32), np.ones((80, 201), dtype=np.float32))
        self.assertEqual(result.shape, (1, 80, 2000))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result[0, :, 10:] == 0).all())

    def test_korean_character_error_ignores_spacing_and_punctuation(self):
        self.assertEqual(edit_distance(normalize("온도를 알려 주세요!"), normalize("온도 알려주세요")), 1)
        self.assertEqual(edit_distance(normalize("ＡＢＣ １２３"), normalize("abc123")), 0)


if __name__ == "__main__":
    unittest.main()
