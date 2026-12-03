"""PDF text extraction using pypdf, preserving page numbers and filenames."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(Exception):
    """Raised when a PDF is empty, scanned without text, encrypted, or unreadable."""


@dataclass
class PageContent:
    """Extracted text from a single PDF page along with its source metadata."""

    text: str
    filename: str
    page: int


def extract_pages_from_pdf(
    file: BinaryIO | str | Path,
    filename: str | None = None,
) -> list[PageContent]:
    """
    Extract text page by page from a PDF file or file-like object.

    Args:
        file: A file path or binary stream (such as Streamlit's UploadedFile).
        filename: Display name of the PDF for source citations.

    Returns:
        A list of PageContent objects for pages that contain extractable text.

    Raises:
        PDFExtractionError: If the file is empty, encrypted, corrupted,
            or appears to be a scanned PDF with no embedded text.
    """
    if isinstance(file, (str, Path)):
        path = Path(file)
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    else:
        resolved_name = filename or getattr(file, "name", "uploaded.pdf")
        # Reset stream pointer so repeated reads in Streamlit don't return 0 bytes.
        file.seek(0)
        raw_bytes = file.read()

    if not raw_bytes:
        raise PDFExtractionError(f"'{resolved_name}' is an empty file (0 bytes).")

    try:
        reader = PdfReader(BytesIO(raw_bytes))
    except PdfReadError as exc:
        raise PDFExtractionError(
            f"Could not read '{resolved_name}'. The file may be corrupted or not a valid PDF."
        ) from exc

    if reader.is_encrypted:
        # Try decrypting with an empty password first (some PDFs have owner-only locks).
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFExtractionError(
                    f"'{resolved_name}' is password-protected and cannot be read."
                )
        except Exception as exc:
            raise PDFExtractionError(
                f"'{resolved_name}' is encrypted and cannot be read."
            ) from exc

    if len(reader.pages) == 0:
        raise PDFExtractionError(f"'{resolved_name}' contains 0 pages.")

    pages: list[PageContent] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = raw_text.strip()
        if cleaned_text:
            pages.append(
                PageContent(
                    text=cleaned_text,
                    filename=resolved_name,
                    page=page_num,
                )
            )

    if not pages:
        raise PDFExtractionError(
            f"No selectable text was found in '{resolved_name}'. "
            "It appears to be a scanned or image-only PDF (OCR is not supported)."
        )

    return pages
