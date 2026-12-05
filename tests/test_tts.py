"""
tests/test_tts.py
Unit tests for text-to-speech chunking, language mapping, and MP3 output in src/tts.py.
Run with: python -m unittest discover -s tests -v
"""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.tts import resolve_language_code, split_text_into_chunks, text_to_speech


class TestTTS(unittest.TestCase):
    def test_resolve_supported_languages(self):
        self.assertEqual(resolve_language_code("English"), "en")
        self.assertEqual(resolve_language_code("Tamil"), "ta")
        self.assertEqual(resolve_language_code("Hindi"), "hi")
        self.assertEqual(resolve_language_code("ta"), "ta")

    def test_split_very_long_text_into_chunks(self):
        # Build a long paragraph of 60 sentences (~1,500 characters)
        long_text = " ".join(["This is a simple test sentence."] * 50)
        chunks = split_text_into_chunks(long_text, max_chars=200)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200)

        # Every word is preserved when chunks are joined back together
        self.assertEqual(" ".join(chunks), long_text)

    def test_text_to_speech_splits_long_text_and_combines_mp3(self):
        calls = []

        class FakeGTTS:
            def __init__(self, text, lang="en", slow=False):
                calls.append((text, lang, slow))

            def write_to_fp(self, fp):
                # Write simulated MP3 chunk bytes
                fp.write(b"ID3-MP3-CHUNK|")

        fake_module = SimpleNamespace(gTTS=FakeGTTS)
        long_text = " ".join(["Sentence one."] * 25)

        with patch.dict(sys.modules, {"gtts": fake_module}):
            mp3_bytes = text_to_speech(long_text, language="Tamil", max_chars=80)

        self.assertGreater(len(calls), 1)
        self.assertTrue(all(lang == "ta" for _, lang, _ in calls))
        self.assertEqual(mp3_bytes, b"ID3-MP3-CHUNK|" * len(calls))


if __name__ == "__main__":
    unittest.main()
