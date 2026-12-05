"""
src/tts.py
Text-to-Speech (TTS) module using gTTS (Google Text-to-Speech).
Converts text into MP3 audio bytes and splits very long text into smaller
chunks so gTTS does not fail on long documents.
"""

from io import BytesIO
import re
from typing import List

from src.utils import clean_text

# Map user-friendly dropdown names to gTTS / EasyOCR language codes
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
}


def resolve_language_code(language: str) -> str:
    """
    Convert a language name (e.g. 'Tamil') or code (e.g. 'ta') into a valid code.
    """
    if not language:
        return "en"
    if language in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[language]

    normalized = language.strip().lower()
    for name, code in SUPPORTED_LANGUAGES.items():
        if normalized == name.lower() or normalized == code:
            return code

    raise ValueError(
        f"Unsupported language '{language}'. Choose from: {', '.join(SUPPORTED_LANGUAGES)}."
    )


def split_text_into_chunks(text: str, max_chars: int = 500) -> List[str]:
    """
    Split long text into smaller parts (under max_chars each) at sentence or
    word boundaries so gTTS does not fail on long inputs.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive number.")

    # Split text into sentences/lines first so pauses sound natural
    sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    chunks: List[str] = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # If a single sentence is still longer than max_chars, split it by words
        if len(sentence) > max_chars:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            words = sentence.split()
            word_chunk = ""
            for word in words:
                # Handle an unusually long single word without spaces
                if len(word) > max_chars:
                    if word_chunk:
                        chunks.append(word_chunk)
                        word_chunk = ""
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i : i + max_chars])
                    continue

                candidate = f"{word_chunk} {word}".strip()
                if len(candidate) <= max_chars:
                    word_chunk = candidate
                else:
                    chunks.append(word_chunk)
                    word_chunk = word
            if word_chunk:
                current_chunk = word_chunk
            continue

        candidate = f"{current_chunk} {sentence}".strip()
        if len(candidate) <= max_chars:
            current_chunk = candidate
        else:
            chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def text_to_speech(
    text: str,
    language: str = "English",
    slow: bool = False,
    max_chars: int = 500,
) -> bytes:
    """
    Convert input text into MP3 audio bytes using gTTS.
    Automatically splits very long text into smaller chunks and combines them.

    Args:
        text: The text to read aloud.
        language: Language name ('English', 'Tamil', 'Hindi') or code ('en', 'ta', 'hi').
        slow: If True, reads the text more slowly.
        max_chars: Maximum characters per gTTS request chunk.

    Returns:
        MP3 audio data as bytes.
    """
    from gtts import gTTS

    chunks = split_text_into_chunks(text, max_chars=max_chars)
    if not chunks:
        raise ValueError("Please enter some text to read aloud.")

    lang_code = resolve_language_code(language)

    # Combine each chunk's MP3 frames into one in-memory MP3 buffer
    audio_buffer = BytesIO()
    for chunk in chunks:
        tts = gTTS(text=chunk, lang=lang_code, slow=slow)
        tts.write_to_fp(audio_buffer)

    audio_buffer.seek(0)
    return audio_buffer.read()
