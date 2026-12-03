"""Cross-encoder reranking to refine candidate chunks before sending them to the LLM."""

import math

from sentence_transformers import CrossEncoder

from rag.vectorstore import RetrievedChunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Re-scores (question, chunk) pairs together using a local cross-encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """
        Score each candidate chunk jointly with the question and return the best top_k.

        Cross-encoders are slower than bi-encoders (vector search), so we only run
        them on a small candidate pool (e.g. top 20) to boost precision.
        """
        if not chunks or not question.strip() or top_k <= 0:
            return []

        pairs = [(question, chunk.text) for chunk in chunks]
        raw_scores = self._model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(chunks, raw_scores):
            # Map raw model logits through sigmoid so scores stay in a clean 0..1 range.
            score = round(1.0 / (1.0 + math.exp(-float(raw_score))), 4)
            reranked.append(
                RetrievedChunk(
                    text=chunk.text,
                    filename=chunk.filename,
                    page=chunk.page,
                    score=score,
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k]
