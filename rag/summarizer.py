"""Two-stage (map-reduce) document summarization for whole-document questions."""

from rag.llm import generate_answer
from rag.vectorstore import RetrievedChunk

SUMMARY_KEYWORDS = ("summarize", "overview", "summary")
DEFAULT_GROUP_SIZE = 10


def is_summary_request(question: str) -> bool:
    """
    Detect if the question asks for a whole-document summary or overview.
    """
    normalized = question.strip().lower()
    if not normalized:
        return False
    return any(keyword in normalized for keyword in SUMMARY_KEYWORDS)


def summarize_document(
    question: str,
    chunks: list[RetrievedChunk],
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[str, list[RetrievedChunk]]:
    """
    Summarize all document chunks in two stages:
      Stage 1: Summarize each group of chunks independently.
      Stage 2: Combine all group summaries into one final answer.

    Returns:
        (final_summary, stage_summary_chunks) so the UI can show intermediate
        section summaries in the expandable Sources panel.
    """
    if not chunks:
        return "No document chunks are available to summarize.", []
    if group_size <= 0:
        raise ValueError("group_size must be a positive integer.")

    # Stage 1: Summarize consecutive groups of chunks.
    stage_summaries: list[RetrievedChunk] = []
    for start in range(0, len(chunks), group_size):
        group = chunks[start : start + group_size]
        group_summary = generate_answer(
            question=(
                "Summarize the key points, methods, data, and conclusions in these "
                "passages concisely."
            ),
            chunks=group,
        )
        # Label each intermediate summary with the first chunk's filename and page.
        stage_summaries.append(
            RetrievedChunk(
                text=group_summary,
                filename=group[0].filename,
                page=group[0].page,
                score=1.0,
            )
        )

    # Stage 2: Combine the group summaries into a single cohesive final answer.
    final_summary = generate_answer(
        question=(
            f"{question}\n\n"
            "Combine all of the section summaries in the context above into one "
            "clear, well-organized overall summary."
        ),
        chunks=stage_summaries,
    )
    return final_summary, stage_summaries
