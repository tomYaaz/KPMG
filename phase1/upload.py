"""Accept only PDF and JPG, and reject files that only pretend to be one."""

from __future__ import annotations

from pathlib import Path

from phase1.errors import UnsupportedFile

MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 5
ALLOWED_SUFFIXES = {".pdf", ".jpg", ".jpeg"}


def validate_upload(filename: str, data: bytes) -> str:
    """Return the normalized suffix, or raise UnsupportedFile."""
    if not data:
        raise UnsupportedFile("empty", "The file is empty.")
    if len(data) > MAX_BYTES:
        raise UnsupportedFile("too_large", "The file is larger than 8 MB.")
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UnsupportedFile(
            "unsupported_type",
            "Only PDF and JPG files are supported.",
        )
    if suffix == ".pdf":
        if not data.startswith(b"%PDF"):
            raise UnsupportedFile("bad_signature", "Only PDF and JPG files are supported.")
        _reject_unreadable_pdf(data)
        return ".pdf"
    if not data.startswith(b"\xff\xd8"):
        raise UnsupportedFile("bad_signature", "Only PDF and JPG files are supported.")
    return ".jpg"


def content_type_for(suffix: str) -> str:
    if suffix == ".pdf":
        return "application/pdf"
    return "image/jpeg"


def _reject_unreadable_pdf(data: bytes) -> None:
    import fitz

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise UnsupportedFile("bad_signature", "Only PDF and JPG files are supported.") from exc
    if document.page_count < 1 or document.page_count > MAX_PAGES:
        raise UnsupportedFile(
            "page_count",
            f"Upload a document of 1 to {MAX_PAGES} pages.",
        )
