"""Utilities for extracting and cleaning resume text from PDF documents."""

from io import BytesIO
import re
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def clean_text(text: str) -> str:
    """Normalize excessive whitespace while keeping line structure readable."""
    if not text:
        return ""

    # Normalize Windows/old Mac line endings to '\n'
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse horizontal whitespace within each line and trim edges
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in normalized.split("\n")]

    # Collapse consecutive blank lines to at most a single blank line
    cleaned_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract and clean text from PDF bytes using pypdf.

    Raises:
        ValueError: If the PDF bytes are empty, corrupted, or contain no extractable text.
    """
    if not file_bytes or not file_bytes.strip():
        raise ValueError("PDF file is empty.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except (PdfReadError, Exception) as exc:
        raise ValueError(f"Failed to read PDF file (corrupted or invalid PDF): {exc}") from exc

    if len(reader.pages) == 0:
        raise ValueError("PDF file contains no pages.")

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError(f"Failed to extract text from PDF page: {exc}") from exc
        if text.strip():
            page_texts.append(text)

    combined = clean_text("\n\n".join(page_texts))
    if not combined:
        raise ValueError("PDF file contains no extractable text (it may be scanned or image-only).")

    return combined
