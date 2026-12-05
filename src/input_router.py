"""
src/input_router.py
Detects the type of user input (camera photo, uploaded file, or voice recording)
and routes it to the right AI model:
- Scanned image or PDF          -> EasyOCR text extraction
- Photo with little/no text     -> BLIP image caption
- Voice / audio recording       -> Whisper speech transcript

Also builds a friendly assistant prompt (e.g., "I found a bank letter. What
would you like me to do?") and handles the 4 quick-reply actions.
"""

from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional
import wave

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.ocr import (
    IMAGE_EXTENSIONS,
    _is_blank_image,
    _read_file_input,
    extract_text,
)
from src.simplify import get_readability_metrics, get_simplifier_pipeline, simplify_text
from src.utils import clean_text, count_words

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
QUICK_REPLIES = ["Simplify", "Summarize", "What do I need to do?", "Translate"]

# Model caches so heavy models only load once
_BLIP_PIPELINE = None
_WHISPER_PIPELINE = None


def get_blip_pipeline(model_name: str = "Salesforce/blip-image-captioning-base"):
    """
    Load and cache the BLIP image captioning pipeline.
    """
    global _BLIP_PIPELINE
    if _BLIP_PIPELINE is None:
        from transformers import pipeline

        _BLIP_PIPELINE = pipeline("image-to-text", model=model_name)
    return _BLIP_PIPELINE


def get_whisper_pipeline(model_name: str = "openai/whisper-tiny"):
    """
    Load and cache the Whisper speech-to-text pipeline.
    """
    global _WHISPER_PIPELINE
    if _WHISPER_PIPELINE is None:
        from transformers import pipeline

        _WHISPER_PIPELINE = pipeline("automatic-speech-recognition", model=model_name)
    return _WHISPER_PIPELINE


def caption_image(image_bytes: bytes) -> str:
    """
    Describe a photo with little or no text using BLIP image captioning.
    """
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unreadable image file. Cannot generate caption.") from exc

    if _is_blank_image(np.array(image)):
        raise ValueError("The image appears to be blank.")

    captioner = get_blip_pipeline()
    result = captioner(image)
    caption = result[0]["generated_text"].strip()
    return clean_text(caption)


def _decode_wav_bytes(audio_bytes: bytes) -> Optional[Dict[str, object]]:
    """
    Decode standard PCM WAV bytes (such as Streamlit's st.audio_input) into a
    NumPy float32 waveform dict so Whisper can transcribe without requiring ffmpeg.
    """
    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except wave.Error:
        return None

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return {"raw": audio, "sampling_rate": sample_rate}


def transcribe_audio(audio_file) -> str:
    """
    Transcribe recorded or uploaded audio into text using Whisper.
    """
    audio_bytes, _, _ = _read_file_input(audio_file)
    if not audio_bytes:
        raise ValueError("The audio recording is empty.")

    whisper = get_whisper_pipeline()
    wav_payload = _decode_wav_bytes(audio_bytes)
    result = whisper(wav_payload if wav_payload is not None else audio_bytes)

    transcript = clean_text(result.get("text", ""))
    if not transcript:
        raise ValueError("No speech was detected in the audio recording.")
    return transcript


def detect_content_label(text: str, route: str) -> str:
    """
    Guess a friendly description of what was found (e.g. 'a bank letter')
    based on simple keywords and the route used.
    """
    lowered = (text or "").lower()

    if route == "blip_caption":
        return "a photo"
    if route == "whisper_transcript":
        return "a voice recording"

    if any(word in lowered for word in ("bank", "account", "statement", "balance", "routing")):
        return "a bank letter"
    if any(word in lowered for word in ("prescription", "dosage", "tablet", "clinic", "doctor", "patient")):
        return "a medical document"
    if any(word in lowered for word in ("invoice", "bill", "payment due", "amount due", "overdue")):
        return "a bill or payment notice"
    if any(word in lowered for word in ("appointment", "reminder", "schedule")):
        return "an appointment notice"
    return "a document"


def _is_pdf(file_bytes: bytes, filename: str, mime_type: str) -> bool:
    ext = Path(filename).suffix.lower() if filename else ""
    return (
        ext == ".pdf"
        or mime_type == "application/pdf"
        or file_bytes.lstrip().startswith(b"%PDF")
    )


def _is_audio(file_bytes: bytes, filename: str, mime_type: str) -> bool:
    ext = Path(filename).suffix.lower() if filename else ""
    return (
        ext in AUDIO_EXTENSIONS
        or mime_type.startswith("audio/")
        or file_bytes[:4] == b"RIFF"
        or file_bytes[:3] == b"ID3"
    )


def route_input(
    camera_input=None,
    file_uploader=None,
    audio_input=None,
    languages: Optional[List[str]] = None,
    min_words_for_ocr: int = 5,
) -> Dict[str, object]:
    """
    Inspect whichever input was provided (camera_input, file_uploader, or
    audio_input), route it to EasyOCR, BLIP, or Whisper, and return a structured
    response with the assistant prompt and 4 quick-reply options.
    """
    if audio_input is not None:
        transcript = transcribe_audio(audio_input)
        label = detect_content_label(transcript, "whisper_transcript")
        return {
            "route": "whisper_transcript",
            "label": label,
            "text": transcript,
            "assistant_message": f"I found {label}. What would you like me to do?",
            "quick_replies": list(QUICK_REPLIES),
        }

    chosen_file = camera_input if camera_input is not None else file_uploader
    if chosen_file is None:
        raise ValueError("Please provide a camera photo, uploaded file, or audio recording.")

    file_bytes, filename, mime_type = _read_file_input(chosen_file)
    if not file_bytes:
        raise ValueError("The provided file is empty.")

    # Route 1: Uploaded audio file
    if _is_audio(file_bytes, filename, mime_type):
        transcript = transcribe_audio(chosen_file)
        label = detect_content_label(transcript, "whisper_transcript")
        return {
            "route": "whisper_transcript",
            "label": label,
            "text": transcript,
            "assistant_message": f"I found {label}. What would you like me to do?",
            "quick_replies": list(QUICK_REPLIES),
        }

    # Route 2: PDF -> EasyOCR
    if _is_pdf(file_bytes, filename, mime_type):
        ocr_text = extract_text(chosen_file, languages=languages)
        label = detect_content_label(ocr_text, "ocr")
        return {
            "route": "ocr",
            "label": label,
            "text": ocr_text,
            "assistant_message": f"I found {label}. What would you like me to do?",
            "quick_replies": list(QUICK_REPLIES),
        }

    # Validate image extension if a filename with extension is present
    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Please use a PNG, JPG, PDF, or audio file."
        )

    # Route 3: Image -> try EasyOCR first; if little/no text, fall back to BLIP caption
    ocr_text = ""
    try:
        ocr_text = extract_text(chosen_file, languages=languages)
    except ValueError as exc:
        # Propagate blank/unreadable image errors directly
        lowered_err = str(exc).lower()
        if "blank" in lowered_err and "no readable text" not in lowered_err:
            raise
        if "unreadable" in lowered_err:
            raise

    if count_words(ocr_text) >= min_words_for_ocr:
        label = detect_content_label(ocr_text, "ocr")
        return {
            "route": "ocr",
            "label": label,
            "text": ocr_text,
            "assistant_message": f"I found {label}. What would you like me to do?",
            "quick_replies": list(QUICK_REPLIES),
        }

    # Photo with little or no text -> BLIP image caption
    caption = caption_image(file_bytes)
    combined_text = caption
    if ocr_text:
        combined_text = f"{caption}\n\nDetected text on image: {ocr_text}"

    label = detect_content_label(combined_text, "blip_caption")
    return {
        "route": "blip_caption",
        "label": label,
        "text": combined_text,
        "assistant_message": f"I found {label}. What would you like me to do?",
        "quick_replies": list(QUICK_REPLIES),
    }


def run_quick_action(
    action: str,
    text: str,
    simplify_level: str = "Medium",
    target_language: str = "English",
) -> Dict[str, object]:
    """
    Execute one of the 4 quick-reply actions on extracted/captioned/transcribed text.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("There is no text available for this action.")

    if action == "Simplify":
        output = simplify_text(cleaned, level=simplify_level)
        before = get_readability_metrics(cleaned)
        after = get_readability_metrics(output)
        return {
            "content": f"**Simplified ({simplify_level}):**\n\n{output}",
            "result_text": output,
            "grade_before": before["flesch_kincaid_grade"],
            "grade_after": after["flesch_kincaid_grade"],
        }

    generator = get_simplifier_pipeline()

    if action == "Summarize":
        prompt = f"Summarize the main points of this text in 2 or 3 short, simple sentences:\n{cleaned}"
        output = generator(prompt, max_length=160, do_sample=False)[0]["generated_text"].strip()
        return {"content": f"**Summary:**\n\n{output}", "result_text": output}

    if action == "What do I need to do?":
        prompt = (
            "List the exact action items, deadlines, or next steps the reader needs to take "
            f"from this text in clear, simple language:\n{cleaned}"
        )
        output = generator(prompt, max_length=180, do_sample=False)[0]["generated_text"].strip()
        return {"content": f"**What You Need To Do:**\n\n{output}", "result_text": output}

    if action == "Translate":
        prompt = f"Translate the following text to {target_language}:\n{cleaned}"
        output = generator(prompt, max_length=200, do_sample=False)[0]["generated_text"].strip()
        return {
            "content": f"**Translated ({target_language}):**\n\n{output}",
            "result_text": output,
        }

    raise ValueError(f"Unknown quick-reply action: '{action}'.")
