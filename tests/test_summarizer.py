"""Unit tests for summarize-mode keyword detection and two-stage summarization."""

import pytest

from rag import summarizer
from rag.summarizer import is_summary_request, summarize_document
from rag.vectorstore import RetrievedChunk


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Summarize this document", True),
        ("Can you give me a quick summary of the paper?", True),
        ("Provide an OVERVIEW of the uploaded PDF", True),
        ("Please summarize the key results.", True),
        ("What are the doses of Vildagliptin?", False),
        ("How many days of vacation do employees get?", False),
        ("", False),
        ("   ", False),
    ],
)
def test_is_summary_request_detection(question, expected):
    assert is_summary_request(question) is expected


def test_summarize_document_two_stages(monkeypatch):
    calls: list[str] = []

    def fake_generate_answer(question, chunks, chat_history=None, provider=None):
        calls.append(question)
        if "Combine all of the section summaries" in question:
            return f"Final combined summary from {len(chunks)} sections."
        return f"Group summary ({len(chunks)} chunks, starting page {chunks[0].page})."

    monkeypatch.setattr(summarizer, "generate_answer", fake_generate_answer)

    chunks = [
        RetrievedChunk(text=f"Chunk {i}", filename="doc.pdf", page=i + 1, score=1.0)
        for i in range(5)
    ]

    final_summary, stage_summaries = summarize_document(
        question="Summarize the whole PDF",
        chunks=chunks,
        group_size=2,
    )

    # 5 chunks with group_size=2 -> 3 Stage-1 groups + 1 Stage-2 combine call = 4 calls.
    assert len(calls) == 4
    assert len(stage_summaries) == 3
    assert "Final combined summary from 3 sections." == final_summary
