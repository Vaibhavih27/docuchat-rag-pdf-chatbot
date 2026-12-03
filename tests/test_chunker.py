"""Unit tests for the overlapping text chunker."""

import pytest

from rag.chunker import chunk_pages
from rag.loader import PageContent


def test_chunk_pages_splits_with_overlap_and_metadata():
    text = " ".join(f"word{i}" for i in range(120))  # ~770 characters
    pages = [PageContent(text=text, filename="sample.pdf", page=3)]

    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)

    assert len(chunks) >= 3
    assert all(c.filename == "sample.pdf" for c in chunks)
    assert all(c.page == 3 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.text) <= 300 for c in chunks)

    # Verify consecutive chunks share overlapping text from the boundary.
    tail_words = chunks[0].text.split()[-3:]
    assert any(word in chunks[1].text for word in tail_words)


def test_chunk_pages_short_text_returns_single_chunk():
    pages = [PageContent(text="Short paragraph.", filename="short.pdf", page=1)]

    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 1
    assert chunks[0].text == "Short paragraph."
    assert chunks[0].filename == "short.pdf"
    assert chunks[0].page == 1


def test_chunk_pages_skips_blank_pages():
    pages = [
        PageContent(text="   \n  ", filename="doc.pdf", page=1),
        PageContent(text="Valid text here.", filename="doc.pdf", page=2),
    ]

    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 1
    assert chunks[0].page == 2


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-100, 10),
        (500, -1),
        (200, 200),
        (200, 300),
    ],
)
def test_chunk_pages_rejects_invalid_parameters(chunk_size, chunk_overlap):
    pages = [PageContent(text="Some sample text.", filename="doc.pdf", page=1)]

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
