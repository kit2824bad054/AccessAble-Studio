"""
tests/test_input_router.py
Unit tests for src/input_router.py covering OCR, BLIP captioning,
Whisper transcription, assistant prompt formatting, and quick-reply actions.
Run with: python -m unittest discover -s tests -v
"""

from io import BytesIO
import unittest
from unittest.mock import MagicMock, patch
import wave

from PIL import Image, ImageDraw

from src.input_router import QUICK_REPLIES, route_input


def _make_non_blank_png_bytes(name: str = "photo.png") -> BytesIO:
    """Create a small non-blank PNG image in memory."""
    img = Image.new("RGB", (120, 60), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 110, 50], fill="navy")
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    buf.name = name
    return buf


def _make_wav_bytes(name: str = "voice.wav") -> BytesIO:
    """Create a short silent 16-bit PCM WAV file in memory."""
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    buf.seek(0)
    buf.name = name
    return buf


class TestInputRouter(unittest.TestCase):
    @patch("src.input_router.extract_text")
    def test_routes_scanned_bank_letter_to_ocr(self, mock_extract):
        mock_extract.return_value = (
            "Your bank account statement balance is due on Friday."
        )
        uploaded = _make_non_blank_png_bytes("letter.png")

        result = route_input(file_uploader=uploaded)

        self.assertEqual(result["route"], "ocr")
        self.assertEqual(
            result["assistant_message"],
            "I found a bank letter. What would you like me to do?",
        )
        self.assertEqual(result["quick_replies"], QUICK_REPLIES)

    @patch("src.input_router.get_blip_pipeline")
    @patch("src.input_router.extract_text")
    def test_routes_photo_with_little_text_to_blip(self, mock_extract, mock_blip):
        # Fewer than min_words_for_ocr (5 words) triggers BLIP captioning
        mock_extract.return_value = "EXIT"
        mock_blip.return_value = MagicMock(
            return_value=[{"generated_text": "a green exit sign above a doorway"}]
        )
        camera_img = _make_non_blank_png_bytes("camera.png")

        result = route_input(camera_input=camera_img)

        self.assertEqual(result["route"], "blip_caption")
        self.assertIn("green exit sign", result["text"])
        self.assertEqual(
            result["assistant_message"],
            "I found a photo. What would you like me to do?",
        )
        self.assertEqual(len(result["quick_replies"]), 4)

    @patch("src.input_router.get_whisper_pipeline")
    def test_routes_audio_input_to_whisper(self, mock_whisper):
        mock_whisper.return_value = MagicMock(
            return_value={"text": "Please remind me to pay the water bill tomorrow."}
        )
        audio = _make_wav_bytes("note.wav")

        result = route_input(audio_input=audio)

        self.assertEqual(result["route"], "whisper_transcript")
        self.assertEqual(
            result["text"], "Please remind me to pay the water bill tomorrow."
        )
        self.assertEqual(
            result["assistant_message"],
            "I found a voice recording. What would you like me to do?",
        )
        self.assertEqual(
            result["quick_replies"],
            ["Simplify", "Summarize", "What do I need to do?", "Translate"],
        )


if __name__ == "__main__":
    unittest.main()
