"""
tests/test_simplify.py
Unit tests for simplification levels and error handling in src/simplify.py.
Run with: python -m unittest discover -s tests -v
"""

import unittest
from unittest.mock import MagicMock, patch

from src.simplify import SIMPLIFY_LEVELS, simplify_text


class TestSimplify(unittest.TestCase):
    @patch("src.simplify.get_simplifier_pipeline")
    def test_simplify_text_uses_selected_level(self, mock_get_pipeline):
        fake_pipeline = MagicMock(return_value=[{"generated_text": "Simple output."}])
        mock_get_pipeline.return_value = fake_pipeline

        result = simplify_text("Complex academic paragraph.", level="Very Simple")

        self.assertEqual(result, "Simple output.")
        called_prompt = fake_pipeline.call_args[0][0]
        self.assertIn(SIMPLIFY_LEVELS["Very Simple"]["prompt"], called_prompt)
        self.assertEqual(
            fake_pipeline.call_args[1]["max_length"],
            SIMPLIFY_LEVELS["Very Simple"]["max_length"],
        )

    def test_simplify_text_rejects_empty_or_invalid_level(self):
        with self.assertRaises(ValueError):
            simplify_text("   ")

        with self.assertRaises(ValueError):
            simplify_text("Some text.", level="UnknownLevel")


if __name__ == "__main__":
    unittest.main()
