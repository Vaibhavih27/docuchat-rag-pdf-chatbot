"""Local embeddings (all-MiniLM-L6-v2) and persistent ChromaDB vector storage."""

from dataclasses import dataclass
import os
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag.chunker import TextChunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "pdf_chunks"


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


@dataclass
class RetrievedChunk:
    """A chunk returned from vector similarity search with its source metadata."""

    text: str
    filename: str
    page: int
    score: float


class VectorStore:
    """Manages local embedding generation and persistent ChromaDB storage."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model

        # Load the local SentenceTransformer model once per VectorStore instance.
        self._embedder = SentenceTransformer(self.embedding_model_name)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._get_or_create_collection()

        # In-memory BM25 index kept in sync with ChromaDB for hybrid search.
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._rebuild_bm25_index()

    def _get_or_create_collection(self):
        # Use cosine distance so similarity scores map cleanly to (1 - distance).
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _rebuild_bm25_index(self) -> None:
        """Rebuild the in-memory BM25 index from all chunks stored in ChromaDB."""
        if self._collection.count() == 0:
            self._bm25 = None
            self._bm25_ids = []
            self._bm25_docs = []
            self._bm25_metas = []
            return

        data = self._collection.get(include=["documents", "metadatas"])
        self._bm25_ids = list(data.get("ids") or [])
        self._bm25_docs = list(data.get("documents") or [])
        self._bm25_metas = list(data.get("metadatas") or [])

        tokenized_docs = [_tokenize(doc) for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized_docs) if tokenized_docs else None

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """
        Embed text chunks and upsert them into ChromaDB.

        Returns:
            The number of chunks added or updated.
        """
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        # Normalizing embeddings makes cosine similarity computation exact and fast.
        embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()

        # Deterministic IDs prevent duplicate entries if the same PDF is re-uploaded.
        ids = [
            f"{chunk.filename}::p{chunk.page}::c{chunk.chunk_index}"
            for chunk in chunks
        ]
        metadatas = [
            {
                "filename": chunk.filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        # Keep BM25 keyword index synchronized with the newly added chunks.
        self._rebuild_bm25_index()
        return len(chunks)

    def _vector_query_with_ids(
        self, question: str, top_k: int
    ) -> list[tuple[str, RetrievedChunk]]:
        """Run semantic vector search and return (chunk_id, RetrievedChunk) pairs."""
        total_chunks = self.count()
        if total_chunks == 0 or not question.strip():
            return []

        # ChromaDB raises an error if n_results exceeds the number of stored documents.
        n_results = min(top_k, total_chunks)
        query_embedding = self._embedder.encode(
            [question], normalize_embeddings=True
        ).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[tuple[str, RetrievedChunk]] = []
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            # Convert cosine distance (0 = identical, 2 = opposite) into a similarity score.
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            retrieved.append(
                (
                    chunk_id,
                    RetrievedChunk(
                        text=doc,
                        filename=str(meta.get("filename", "Unknown")),
                        page=int(meta.get("page", 0)),
                        score=similarity,
                    ),
                )
            )
        return retrieved

    def query(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most semantically similar chunks for a user question.
        """
        return [chunk for _, chunk in self._vector_query_with_ids(question, top_k)]

    def _bm25_query_with_ids(
        self, question: str, top_k: int
    ) -> list[tuple[str, RetrievedChunk]]:
        """Run BM25 keyword search and return matching (chunk_id, RetrievedChunk) pairs."""
        if self._bm25 is None or not self._bm25_docs:
            return []

        query_tokens = _tokenize(question)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        # Keep only chunks with at least one matching term (score > 0).
        scored_indices = [
            (idx, float(score)) for idx, score in enumerate(scores) if score > 0
        ]
        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[tuple[str, RetrievedChunk]] = []
        for idx, score in scored_indices[:top_k]:
            meta = self._bm25_metas[idx] if idx < len(self._bm25_metas) else {}
            results.append(
                (
                    self._bm25_ids[idx],
                    RetrievedChunk(
                        text=self._bm25_docs[idx],
                        filename=str(meta.get("filename", "Unknown")),
                        page=int(meta.get("page", 0)),
                        score=round(score, 4),
                    ),
                )
            )
        return results

    def hybrid_query(
        self,
        question: str,
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """
        Combine BM25 keyword search and vector search using Reciprocal Rank Fusion (RRF).

        RRF formula: score(doc) = sum(1 / (rrf_k + rank)) across each retriever.
        """
        total_chunks = self.count()
        if total_chunks == 0 or not question.strip() or top_k <= 0:
            return []

        # Fetch a slightly wider pool from each retriever so RRF has enough overlap.
        candidate_k = min(max(top_k * 2, 20), total_chunks)
        vector_hits = self._vector_query_with_ids(question, top_k=candidate_k)
        bm25_hits = self._bm25_query_with_ids(question, top_k=candidate_k)

        rrf_scores: dict[str, float] = {}
        chunks_by_id: dict[str, RetrievedChunk] = {}

        for rank, (chunk_id, chunk) in enumerate(vector_hits, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks_by_id[chunk_id] = chunk

        for rank, (chunk_id, chunk) in enumerate(bm25_hits, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks_by_id.setdefault(chunk_id, chunk)

        # Normalize by the theoretical maximum (rank 1 in both lists) to stay in 0..1.
        max_possible = 2.0 / (rrf_k + 1)
        ranked_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )

        fused: list[RetrievedChunk] = []
        for chunk_id in ranked_ids[:top_k]:
            chunk = chunks_by_id[chunk_id]
            fused.append(
                RetrievedChunk(
                    text=chunk.text,
                    filename=chunk.filename,
                    page=chunk.page,
                    score=round(rrf_scores[chunk_id] / max_possible, 4),
                )
            )
        return fused

    def list_indexed_files(self) -> list[str]:
        """Return a sorted list of unique PDF filenames currently stored in ChromaDB."""
        if self.count() == 0:
            return []
        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        filenames = {
            str(meta["filename"])
            for meta in metadatas
            if meta and "filename" in meta
        }
        return sorted(filenames)

    def get_all_chunks(self) -> list[RetrievedChunk]:
        """Return all stored chunks ordered by filename, page, and chunk index."""
        if self.count() == 0:
            return []

        data = self._collection.get(include=["documents", "metadatas"])
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        items: list[tuple[tuple[str, int, int], RetrievedChunk]] = []
        for doc, meta in zip(documents, metadatas):
            meta = meta or {}
            filename = str(meta.get("filename", "Unknown"))
            page = int(meta.get("page", 0))
            chunk_idx = int(meta.get("chunk_index", 0))
            items.append(
                (
                    (filename, page, chunk_idx),
                    RetrievedChunk(
                        text=doc,
                        filename=filename,
                        page=page,
                        score=1.0,
                    ),
                )
            )

        items.sort(key=lambda pair: pair[0])
        return [chunk for _, chunk in items]

    def count(self) -> int:
        """Return the total number of chunks currently stored."""
        return self._collection.count()

    def clear(self) -> None:
        """
        Reset the knowledge base by deleting and recreating the ChromaDB collection.
        Deleting via the client avoids OS file-lock issues on Windows sqlite files.
        """
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()
        self._rebuild_bm25_index()
