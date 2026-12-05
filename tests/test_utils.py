"""
tests/test_utils.py
Starter unit tests for utility functions in src/utils.py.
Run with: python -m unittest discover -s tests
"""

import unittest

from src.utils import clean_text, count_words, estimate_reading_time


class TestUtils(unittest.TestCase):
    def test_clean_text_removes_extra_spaces_and_blank_lines(self):
        raw = "  Hello   world  \n\n   This   is   a   test.  \n"
        expected = "Hello world\nThis is a test."
        self.assertEqual(clean_text(raw), expected)

    def test_clean_text_handles_empty_string(self):
        self.assertEqual(clean_text(""), "")

    def test_count_words(self):
        self.assertEqual(count_words("AI AccessAble helps everyone read."), 5)
        self.assertEqual(count_words("   "), 0)

    def test_estimate_reading_time(self):
        # 180 words at 180 wpm should take 1.0 minute
        text = " ".join(["word"] * 180)
        self.assertEqual(estimate_reading_time(text, words_per_minute=180), 1.0)


if __name__ == "__main__":
    unittest.main()
