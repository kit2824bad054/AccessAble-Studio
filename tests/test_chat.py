"""
tests/test_chat.py
Unit tests for src/chat.py (grounded prompt rules, quick-reply prompts,
and token-by-token streaming).
Run with: python -m unittest discover -s tests -v
"""

import unittest
from unittest.mock import MagicMock, patch

import torch

from src.chat import (
    build_chat_messages,
    build_quick_reply_prompt,
    stream_chat_answer,
)


class TestChat(unittest.TestCase):
    def test_build_chat_messages_enforces_grounding_and_facts(self):
        messages = build_chat_messages(
            question="When is the payment due?",
            extracted_content="Dear Alex, please pay $145.50 by May 12, 2026.",
            chat_history=[{"role": "user", "content": "Hello"}],
        )

        system_text = messages[0]["content"]
        self.assertIn("ONLY using the Extracted Content", system_text)
        self.assertIn("numbers, dates, names", system_text)
        self.assertIn("not in the Extracted Content", system_text)
        self.assertIn("$145.50 by May 12, 2026", system_text)
        self.assertEqual(messages[-1]["content"], "When is the payment due?")

    def test_build_chat_messages_rejects_empty_content(self):
        with self.assertRaises(ValueError):
            build_chat_messages(question="What does it say?", extracted_content="   ")

    def test_quick_reply_prompts_cover_all_four_buttons(self):
        for action in ("Simplify", "Summarize", "What do I need to do?", "Translate"):
            prompt = build_quick_reply_prompt(
                action, simplify_level="Very Simple", target_language="Tamil"
            )
            self.assertIn("number, date, name, and amount", prompt.lower())

    @patch("transformers.TextIteratorStreamer")
    @patch("src.chat.get_chat_model")
    def test_stream_chat_answer_yields_tokens(self, mock_get_model, mock_streamer_cls):
        fake_tokenizer = MagicMock()
        fake_tokenizer.eos_token_id = 0
        fake_tokenizer.apply_chat_template.return_value = "<prompt>"
        fake_tokenizer.return_value = MagicMock(
            to=MagicMock(return_value={"input_ids": torch.tensor([[1, 2]])})
        )

        fake_model = MagicMock()
        fake_model.device = "cpu"
        mock_get_model.return_value = (fake_tokenizer, fake_model)

        fake_streamer = MagicMock()
        fake_streamer.__iter__.return_value = iter(["Pay ", "$145.50 ", "by May 12, 2026."])
        mock_streamer_cls.return_value = fake_streamer

        tokens = list(
            stream_chat_answer(
                question="How much do I owe?",
                extracted_content="Please pay $145.50 by May 12, 2026.",
            )
        )

        self.assertEqual("".join(tokens), "Pay $145.50 by May 12, 2026.")
        fake_model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
