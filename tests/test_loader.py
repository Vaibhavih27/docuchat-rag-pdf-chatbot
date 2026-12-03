"""Unit tests for PDF loading and error handling."""

from io import BytesIO

from pypdf import PdfWriter
import pytest

from rag.loader import PDFExtractionError, extract_pages_from_pdf


def test_empty_file_raises_pdf_extraction_error():
    empty_stream = BytesIO(b"")

    with pytest.raises(PDFExtractionError, match="empty file"):
        extract_pages_from_pdf(empty_stream, filename="empty.pdf")


def test_blank_pdf_raises_scanned_pdf_error():
    # Create a valid 1-page PDF that contains no text (simulates a scanned image PDF).
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    buffer.seek(0)

    with pytest.raises(PDFExtractionError, match="scanned or image-only"):
        extract_pages_from_pdf(buffer, filename="scanned.pdf")


def test_invalid_bytes_raises_pdf_extraction_error():
    bad_stream = BytesIO(b"this is definitely not a pdf")

    with pytest.raises(PDFExtractionError, match="Could not read"):
        extract_pages_from_pdf(bad_stream, filename="broken.pdf")
