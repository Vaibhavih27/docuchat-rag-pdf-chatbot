"""Evaluate 4 RAG retrieval configurations on a PDF placed in the eval/ folder."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import tempfile
import time

# Allow running directly as `python eval/run_eval.py` from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.chunker import chunk_pages
from rag.llm import MissingAPIKeyError, generate_answer, get_active_provider_info
from rag.loader import extract_pages_from_pdf
from rag.reranker import Reranker
from rag.vectorstore import RetrievedChunk, VectorStore

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_PATH = EVAL_DIR / "eval_questions.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "results.md"

CONFIGS = [
    ("basic", False, False),
    ("+reranking", True, False),
    ("+hybrid", False, True),
    ("+reranking+hybrid", True, True),
]


@dataclass
class ConfigResult:
    """Measured evaluation metrics for one retrieval configuration."""

    name: str
    num_questions: int
    num_answer_questions: int
    retrieval_hits: int
    retrieval_hit_rate: float
    avg_answer_keyword_match: float
    avg_latency_sec: float


def check_retrieval_hit(
    chunks: list[RetrievedChunk],
    expected_keywords: list[str],
    expected_page: int | None,
) -> bool:
    """
    Return True if the retrieved chunks contain the expected page OR all expected keywords.
    """
    if not chunks:
        return False

    if expected_page is not None and any(c.page == expected_page for c in chunks):
        return True

    cleaned_keywords = [kw.strip().lower() for kw in expected_keywords if kw.strip()]
    if not cleaned_keywords:
        return False

    combined_text = " ".join(c.text.lower() for c in chunks)
    return all(kw in combined_text for kw in cleaned_keywords)


def compute_answer_keyword_match(answer: str, expected_keywords: list[str]) -> float:
    """Return the fraction (0.0 to 1.0) of expected_keywords found in the LLM answer."""
    cleaned_keywords = [kw.strip().lower() for kw in expected_keywords if kw.strip()]
    if not cleaned_keywords or not answer.strip():
        return 0.0

    answer_lower = answer.lower()
    matched = sum(1 for kw in cleaned_keywords if kw in answer_lower)
    return matched / len(cleaned_keywords)


def format_results_markdown(
    pdf_name: str,
    num_chunks: int,
    num_questions: int,
    top_k: int,
    results: list[ConfigResult],
) -> str:
    """Format measured evaluation results as a Markdown summary table."""
    answer_count = results[0].num_answer_questions if results else num_questions
    lines = [
        "# RAG Evaluation Results",
        "",
        f"- **PDF evaluated:** `{pdf_name}`",
        f"- **Indexed chunks:** {num_chunks}",
        f"- **Retrieval questions tested:** {num_questions}",
        f"- **Answer generation questions tested:** {answer_count}",
        f"- **Top-K:** {top_k}",
        "",
        "| Configuration | Retrieval Hit Rate | Answer Keyword Match | Avg Latency (s) |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        hit_pct = f"{r.retrieval_hit_rate * 100:.1f}% ({r.retrieval_hits}/{r.num_questions})"
        kw_pct = (
            f"{r.avg_answer_keyword_match * 100:.1f}% ({r.num_answer_questions}q)"
            if r.num_answer_questions > 0
            else "N/A"
        )
        lines.append(
            f"| `{r.name}` | {hit_pct} | {kw_pct} | {r.avg_latency_sec:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _generate_answer_with_retry(
    question: str,
    chunks: list[RetrievedChunk],
    max_retries: int = 3,
) -> tuple[str, float]:
    """
    Call generate_answer with automatic backoff on 429 rate-limit errors.

    Returns:
        (answer_text, llm_call_seconds) excluding any rate-limit wait time.
    """
    for attempt in range(max_retries + 1):
        call_start = time.perf_counter()
        try:
            answer = generate_answer(question=question, chunks=chunks)
            return answer, time.perf_counter() - call_start
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if not is_rate_limit or attempt >= max_retries:
                raise

            # Respect server-suggested retryDelay if present, otherwise wait 45s.
            match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", msg)
            wait_seconds = int(match.group(1)) + 2 if match else 45
            print(f"Rate limit hit (429); waiting {wait_seconds}s before retry...")
            time.sleep(wait_seconds)

    raise RuntimeError("Unreachable retry state")


def _retrieve_for_config(
    store: VectorStore,
    reranker: Reranker | None,
    question: str,
    top_k: int,
    use_reranking: bool,
    use_hybrid: bool,
) -> list[RetrievedChunk]:
    """Run one retrieval configuration matching app.py's pipeline."""
    candidate_k = 20 if use_reranking else top_k
    if use_hybrid:
        candidates = store.hybrid_query(question, top_k=candidate_k)
    else:
        candidates = store.query(question, top_k=candidate_k)

    if use_reranking and reranker is not None:
        return reranker.rerank(question, candidates, top_k=top_k)
    return candidates


def run_evaluation(
    eval_dir: Path = EVAL_DIR,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    top_k: int = 4,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    answer_limit: int | None = None,
) -> int:
    """Execute the 4-configuration evaluation and write results to eval/results.md."""
    pdf_files = sorted(eval_dir.glob("*.pdf"))
    if not pdf_files:
        print("Put a PDF in eval/ and fill eval_questions.json first.")
        return 1

    if not questions_path.exists():
        print(f"Questions file not found: {questions_path}")
        return 1

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        print("eval_questions.json must contain a non-empty list of question objects.")
        return 1

    if any("REPLACE_WITH_" in str(item.get("question", "")) for item in questions):
        print(
            "Warning: eval_questions.json still contains template placeholder text. "
            "Update it with real questions for your PDF for meaningful results."
        )

    provider, model_name, has_valid_key = get_active_provider_info()
    if not has_valid_key:
        print(
            f"Missing API key for LLM provider '{provider}' ({model_name}). "
            "Configure your .env file before running evaluation."
        )
        return 1

    pdf_path = pdf_files[0]
    print(f"Using PDF: {pdf_path.name}")
    pages = extract_pages_from_pdf(pdf_path, filename=pdf_path.name)
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Extracted {len(pages)} pages -> {len(chunks)} chunks.")

    # Use a temporary ChromaDB directory so evaluation never modifies ./chroma_db.
    # ignore_cleanup_errors=True avoids Windows file-lock errors from ChromaDB handles.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        store = VectorStore(persist_dir=tmp_dir, collection_name="eval_chunks")
        store.add_chunks(chunks)
        reranker = Reranker()

        all_results: list[ConfigResult] = []
        max_answer_q = (
            len(questions) if answer_limit is None else min(answer_limit, len(questions))
        )
        for config_name, use_reranking, use_hybrid in CONFIGS:
            print(f"\nEvaluating configuration: {config_name} ...")
            hits = 0
            kw_scores: list[float] = []
            latencies: list[float] = []

            for idx, item in enumerate(questions):
                q_text = str(item["question"])
                expected_kw = list(item.get("expected_keywords") or [])
                expected_page = item.get("expected_page")

                retrieval_start = time.perf_counter()
                retrieved = _retrieve_for_config(
                    store=store,
                    reranker=reranker,
                    question=q_text,
                    top_k=top_k,
                    use_reranking=use_reranking,
                    use_hybrid=use_hybrid,
                )
                elapsed = time.perf_counter() - retrieval_start

                if idx < max_answer_q:
                    try:
                        answer, llm_elapsed = _generate_answer_with_retry(
                            question=q_text,
                            chunks=retrieved,
                        )
                    except MissingAPIKeyError as exc:
                        print(str(exc))
                        return 1
                    except Exception as exc:
                        print(
                            f"LLM error on '{config_name}' question {idx + 1}: {exc}\n"
                            "Tip: If you hit API quota limits, re-run with --answer-limit 8."
                        )
                        return 1
                    elapsed += llm_elapsed
                    kw_scores.append(compute_answer_keyword_match(answer, expected_kw))

                if check_retrieval_hit(retrieved, expected_kw, expected_page):
                    hits += 1
                latencies.append(elapsed)

            n = len(questions)
            all_results.append(
                ConfigResult(
                    name=config_name,
                    num_questions=n,
                    num_answer_questions=len(kw_scores),
                    retrieval_hits=hits,
                    retrieval_hit_rate=hits / n,
                    avg_answer_keyword_match=(
                        sum(kw_scores) / len(kw_scores) if kw_scores else 0.0
                    ),
                    avg_latency_sec=sum(latencies) / n,
                )
            )

    markdown_report = format_results_markdown(
        pdf_name=pdf_path.name,
        num_chunks=len(chunks),
        num_questions=len(questions),
        top_k=top_k,
        results=all_results,
    )

    print("\n" + markdown_report)
    results_path.write_text(markdown_report, encoding="utf-8")
    print(f"Saved results to {results_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate basic, +reranking, +hybrid, and +reranking+hybrid RAG configs."
    )
    parser.add_argument("--top-k", type=int, default=4, help="Final chunks passed to LLM.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in chars.")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap in chars.")
    parser.add_argument(
        "--answer-limit",
        type=int,
        default=None,
        help="Optional cap on how many questions generate LLM answers (retrieval still tests all).",
    )
    args = parser.parse_args()

    return run_evaluation(
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        answer_limit=args.answer_limit,
    )


if __name__ == "__main__":
    sys.exit(main())
