"""Split extracted PDF pages into overlapping text chunks with metadata."""

from dataclasses import dataclass

from rag.loader import PageContent


@dataclass
class TextChunk:
    """A single chunk of text ready to be embedded and stored in the vector DB."""

    text: str
    filename: str
    page: int
    chunk_index: int


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """
    Find a clean boundary (newline or space) near max_end so words aren't cut in half.
    Falls back to max_end if no whitespace appears in the last 20% of the window.
    """
    if max_end >= len(text):
        return len(text)

    # Only look back within the trailing 20% of the chunk so chunks stay near target size.
    window_size = max_end - start
    min_acceptable_end = start + int(window_size * 0.8)

    for sep in ("\n\n", "\n", " "):
        idx = text.rfind(sep, min_acceptable_end, max_end)
        if idx != -1:
            return idx + len(sep)

    return max_end


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """
    Split a list of PDF pages into overlapping character chunks.

    Overlap ensures sentences or concepts straddling a chunk boundary aren't lost
    during retrieval.

    Args:
        pages: Extracted PageContent objects from rag.loader.
        chunk_size: Maximum character length of each chunk.
        chunk_overlap: Number of characters shared between consecutive chunks.

    Returns:
        A flat list of TextChunk objects preserving filename, page, and chunk index.

    Raises:
        ValueError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    chunks: list[TextChunk] = []
    global_chunk_index = 0

    for page_item in pages:
        text = page_item.text.strip()
        if not text:
            continue

        start = 0
        text_len = len(text)

        while start < text_len:
            raw_end = min(start + chunk_size, text_len)
            end = _find_split_end(text, start, raw_end)

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        filename=page_item.filename,
                        page=page_item.page,
                        chunk_index=global_chunk_index,
                    )
                )
                global_chunk_index += 1

            if end >= text_len:
                break

            # Advance by (end - chunk_overlap), guaranteed to move forward at least 1 char.
            next_start = max(start + 1, end - chunk_overlap)
            start = next_start

    return chunks
