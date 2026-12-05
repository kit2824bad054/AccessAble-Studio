"""
tests/test_ocr.py
Two simple unit tests for extract_text() in src/ocr.py using a sample image.
Run with: python -m unittest discover -s tests -v
"""

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from src.ocr import extract_text

# Path to the sample image stored in data/
SAMPLE_IMAGE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample.png"


class TestOCR(unittest.TestCase):
    @patch("src.ocr.get_ocr_reader")
    def test_extract_text_from_sample_image(self, mock_get_reader):
        """
        Test 1: extract_text reads a real sample PNG image and returns a clean string.
        Note: We mock EasyOCR's reader here so the test runs quickly offline
        without downloading OCR model weights.
        """
        fake_reader = MagicMock()
        fake_reader.readtext.return_value = ["  Hello  ", "AI   AccessAble  "]
        mock_get_reader.return_value = fake_reader

        result = extract_text(SAMPLE_IMAGE_PATH)

        self.assertEqual(result, "Hello\nAI AccessAble")
        fake_reader.readtext.assert_called_once()

    def test_extract_text_raises_error_for_blank_image(self):
        """
        Test 2: extract_text raises a clear ValueError when given a blank image.
        """
        # Create a solid white (blank) PNG image in memory
        blank_image = Image.new("RGB", (100, 100), color="white")
        buffer = BytesIO()
        blank_image.save(buffer, format="PNG")
        buffer.seek(0)
        buffer.name = "blank.png"

        with self.assertRaises(ValueError) as context:
            extract_text(buffer)

        self.assertIn("blank", str(context.exception).lower())


if __name__ == "__main__":
    unittest.main()
