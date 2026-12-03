"""Integration tests for embedding generation and ChromaDB retrieval."""

import pytest

from rag.chunker import TextChunk
from rag.reranker import Reranker
from rag.vectorstore import RetrievedChunk, VectorStore


@pytest.fixture()
def temp_vector_store(tmp_path):
    """Create an isolated persistent ChromaDB store in a temporary directory."""
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma_test"),
        collection_name="test_collection",
    )
    return store


def test_add_query_and_clear_vector_store(temp_vector_store):
    chunks = [
        TextChunk(
            text="Python uses indentation to define code blocks and supports dynamic typing.",
            filename="python_guide.pdf",
            page=1,
            chunk_index=0,
        ),
        TextChunk(
            text="The annual company retreat will be held in Lisbon from October 12 to 15.",
            filename="hr_handbook.pdf",
            page=4,
            chunk_index=1,
        ),
        TextChunk(
            text="ChromaDB stores vector embeddings on disk for fast semantic similarity search.",
            filename="rag_notes.pdf",
            page=2,
            chunk_index=2,
        ),
    ]

    added = temp_vector_store.add_chunks(chunks)
    assert added == 3
    assert temp_vector_store.count() == 3
    assert temp_vector_store.list_indexed_files() == [
        "hr_handbook.pdf",
        "python_guide.pdf",
        "rag_notes.pdf",
    ]

    # Query specifically for the retreat location; hr_handbook.pdf should rank first.
    results = temp_vector_store.query("Where is the annual company retreat?", top_k=2)
    assert len(results) == 2
    assert results[0].filename == "hr_handbook.pdf"
    assert results[0].page == 4
    assert "Lisbon" in results[0].text
    assert 0.0 <= results[0].score <= 1.0

    # Requesting more chunks than stored should safely return all 3 without error.
    all_results = temp_vector_store.query("Python", top_k=10)
    assert len(all_results) == 3

    # Clear should reset the collection back to empty.
    temp_vector_store.clear()
    assert temp_vector_store.count() == 0
    assert temp_vector_store.list_indexed_files() == []
    assert temp_vector_store.query("Lisbon", top_k=4) == []


def test_reranker_promotes_most_relevant_chunk():
    candidates = [
        RetrievedChunk(
            text="Quarterly office supplies include notebooks, pens, and printer paper.",
            filename="office.pdf",
            page=1,
            score=0.80,
        ),
        RetrievedChunk(
            text="The office kitchen is stocked with coffee and tea on Mondays.",
            filename="office.pdf",
            page=2,
            score=0.75,
        ),
        RetrievedChunk(
            text="Employees receive 20 days of paid annual vacation per calendar year.",
            filename="hr_policy.pdf",
            page=5,
            score=0.60,
        ),
    ]

    reranker = Reranker()
    reranked = reranker.rerank(
        "How many days of paid vacation do employees get?",
        candidates,
        top_k=2,
    )

    assert len(reranked) == 2
    assert reranked[0].filename == "hr_policy.pdf"
    assert reranked[0].page == 5
    assert "20 days" in reranked[0].text
    assert 0.0 <= reranked[0].score <= 1.0


def test_hybrid_search_and_bm25_lifecycle(temp_vector_store):
    initial_chunks = [
        TextChunk(
            text="Error code XJ-9042 indicates a timeout on the payment gateway.",
            filename="ops_manual.pdf",
            page=7,
            chunk_index=0,
        ),
        TextChunk(
            text="General troubleshooting steps include checking network cables.",
            filename="ops_manual.pdf",
            page=2,
            chunk_index=1,
        ),
    ]
    temp_vector_store.add_chunks(initial_chunks)

    # Exact identifier XJ-9042 should be surfaced #1 by hybrid search.
    hits = temp_vector_store.hybrid_query("What does XJ-9042 mean?", top_k=2)
    assert len(hits) == 2
    assert "XJ-9042" in hits[0].text
    assert 0.0 <= hits[0].score <= 1.0

    # Adding a new PDF must rebuild BM25 so new keywords are immediately searchable.
    new_chunks = [
        TextChunk(
            text="Project Zephyr-77 launches in Q4 for enterprise customers.",
            filename="roadmap.pdf",
            page=1,
            chunk_index=0,
        ),
    ]
    temp_vector_store.add_chunks(new_chunks)
    new_hits = temp_vector_store.hybrid_query("Zephyr-77", top_k=1)
    assert len(new_hits) == 1
    assert new_hits[0].filename == "roadmap.pdf"

    # Clearing must reset both ChromaDB and the BM25 index.
    temp_vector_store.clear()
    assert temp_vector_store.hybrid_query("XJ-9042", top_k=4) == []
