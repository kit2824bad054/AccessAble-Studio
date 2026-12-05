"""
src/utils.py
Shared helper functions for cleaning text, estimating reading time,
and measuring OCR accuracy.
"""

import re


def clean_text(text: str) -> str:
    """
    Remove extra spaces and blank lines to make extracted text cleaner.
    """
    if not text:
        return ""

    # Replace multiple spaces/tabs with a single space on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Keep only non-empty lines and join them cleanly
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines)


def count_words(text: str) -> int:
    """
    Return the number of words in the given text.
    """
    if not text or not text.strip():
        return 0
    return len(text.split())


def estimate_reading_time(text: str, words_per_minute: int = 180) -> float:
    """
    Estimate how many minutes it takes to read the text aloud or silently.
    """
    words = count_words(text)
    if words == 0 or words_per_minute <= 0:
        return 0.0
    return round(words / words_per_minute, 2)


def calculate_wer(reference_text: str, ocr_text: str) -> float:
    """
    Calculate Word Error Rate (WER) between ground-truth text and OCR output.
    Lower WER means better OCR accuracy (0.0 is a perfect match).
    """
    from jiwer import wer

    return float(wer(reference_text, ocr_text))
