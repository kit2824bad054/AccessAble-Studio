"""
src/ocr.py
Optical Character Recognition (OCR) helpers using EasyOCR and pdf2image.
Extracts readable text from uploaded images (PNG/JPG) and PDF documents.
"""

from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils import clean_text

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Cache the EasyOCR reader so the model is only loaded once into memory
_READER_CACHE = {}


def get_ocr_reader(languages: Optional[List[str]] = None):
    """
    Create or reuse an EasyOCR Reader for the given languages.
    Defaults to English ('en').
    """
    import easyocr

    if languages is None:
        languages = ["en"]

    key = tuple(languages)
    if key not in _READER_CACHE:
        # gpu=False ensures it runs safely on laptops without a dedicated GPU
        _READER_CACHE[key] = easyocr.Reader(languages, gpu=False)
    return _READER_CACHE[key]


def _read_file_input(file) -> Tuple[bytes, str, str]:
    """
    Read raw bytes, filename, and MIME type from a file path or file-like object
    (such as a Streamlit UploadedFile).
    """
    if file is None:
        raise ValueError("No file provided. Please upload a PNG, JPG, or PDF file.")

    # Case 1: Path string or Path object
    if isinstance(file, (str, Path)):
        path = Path(file)
        if not path.exists():
            raise ValueError(f"File not found: {path}")
        try:
            return path.read_bytes(), path.name, ""
        except OSError as exc:
            raise ValueError(f"Could not read file '{path.name}': {exc}") from exc

    # Case 2: Streamlit UploadedFile (has .getvalue())
    filename = getattr(file, "name", "") or ""
    mime_type = getattr(file, "type", "") or ""
    if hasattr(file, "getvalue"):
        data = file.getvalue()
        return data, filename, mime_type

    # Case 3: Standard binary file-like object (e.g., BytesIO or open(..., "rb"))
    if hasattr(file, "read"):
        if hasattr(file, "seek"):
            file.seek(0)
        data = file.read()
        if isinstance(data, str):
            raise ValueError("File must be opened in binary mode.")
        return data, filename, mime_type

    raise ValueError("Unsupported file input. Please provide a valid image or PDF.")


def _is_blank_image(image_array: np.ndarray) -> bool:
    """
    Return True if the image has no visual variation (e.g., solid white/black).
    """
    return int(image_array.min()) == int(image_array.max())


def _ocr_image_array(
    image_array: np.ndarray, reader
) -> str:
    """
    Run EasyOCR on a single RGB NumPy image array and return cleaned text.
    """
    # detail=0 returns a simple list of detected text lines
    lines = reader.readtext(image_array, detail=0)
    return clean_text("\n".join(lines))


def extract_text_from_image(
    image_bytes: bytes, languages: Optional[List[str]] = None
) -> str:
    """
    Extract text from an image (PNG, JPG, JPEG) provided as raw bytes.
    """
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Unreadable image file. Please upload a valid PNG or JPG image."
        ) from exc

    image_array = np.array(image)
    if _is_blank_image(image_array):
        raise ValueError("The uploaded image is blank and contains no text.")

    reader = get_ocr_reader(languages)
    text = _ocr_image_array(image_array, reader)
    if not text:
        raise ValueError(
            "No readable text was found in the image. It may be blank or too blurry."
        )
    return text


def extract_text_from_pdf(
    pdf_bytes: bytes, languages: Optional[List[str]] = None
) -> str:
    """
    Convert each PDF page into an image and run EasyOCR on every page.
    Page breaks are marked with '--- Page N ---'.
    """
    try:
        from pdf2image import convert_from_bytes
    except ImportError as exc:
        raise ValueError(
            "PDF support requires 'pdf2image'. Please run: pip install pdf2image"
        ) from exc

    try:
        pages = convert_from_bytes(pdf_bytes)
    except Exception as exc:
        raise ValueError(
            f"Could not read the PDF file (make sure it is a valid PDF and Poppler is installed): {exc}"
        ) from exc

    if not pages:
        raise ValueError("The PDF file has no pages.")

    reader = get_ocr_reader(languages)
    extracted_pages = []

    for page_number, page_image in enumerate(pages, start=1):
        page_array = np.array(page_image.convert("RGB"))
        if _is_blank_image(page_array):
            continue

        page_text = _ocr_image_array(page_array, reader)
        if page_text:
            extracted_pages.append(f"--- Page {page_number} ---\n{page_text}")

    if not extracted_pages:
        raise ValueError("No readable text was found in any page of the PDF.")

    return "\n\n".join(extracted_pages)


def extract_text(file, languages: Optional[List[str]] = None) -> str:
    """
    Extract text from an uploaded image (PNG/JPG) or PDF file.

    Args:
        file: A Streamlit UploadedFile, file path, or binary file-like object.
        languages: Optional list of EasyOCR language codes (defaults to ['en']).

    Returns:
        A clean string of extracted text. PDF pages are separated with
        '--- Page N ---' markers.

    Raises:
        ValueError: If the file is empty, blank, unreadable, or unsupported.
    """
    file_bytes, filename, mime_type = _read_file_input(file)

    if not file_bytes:
        raise ValueError("The uploaded file is empty and cannot be read.")

    extension = Path(filename).suffix.lower() if filename else ""

    # Detect PDFs by extension, MIME type, or '%PDF' file header
    is_pdf = (
        extension == ".pdf"
        or mime_type == "application/pdf"
        or file_bytes.lstrip().startswith(b"%PDF")
    )

    if is_pdf:
        return extract_text_from_pdf(file_bytes, languages=languages)

    # Reject clearly unsupported file extensions (e.g., .txt, .docx)
    if extension and extension not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension}'. Please upload a PNG, JPG, or PDF file."
        )

    return extract_text_from_image(file_bytes, languages=languages)
