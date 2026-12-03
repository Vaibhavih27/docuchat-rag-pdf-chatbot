"""Unit tests for the evaluation helpers and empty-eval-folder check."""

from eval.run_eval import (
    ConfigResult,
    check_retrieval_hit,
    compute_answer_keyword_match,
    format_results_markdown,
    run_evaluation,
)
from rag.vectorstore import RetrievedChunk


def test_run_evaluation_prints_message_when_no_pdf_present(tmp_path, capsys):
    exit_code = run_evaluation(
        eval_dir=tmp_path,
        questions_path=tmp_path / "eval_questions.json",
        results_path=tmp_path / "results.md",
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Put a PDF in eval/ and fill eval_questions.json first." in captured.out


def test_check_retrieval_hit_by_page_or_keywords():
    chunks = [
        RetrievedChunk(
            text="The warranty lasts 24 months from the purchase date.",
            filename="manual.pdf",
            page=3,
            score=0.85,
        )
    ]

    assert check_retrieval_hit(chunks, ["warranty", "24 months"], expected_page=99) is True
    assert check_retrieval_hit(chunks, ["missing_word"], expected_page=3) is True
    assert check_retrieval_hit(chunks, ["missing_word"], expected_page=99) is False


def test_compute_answer_keyword_match():
    answer = "Under the policy, employees receive 20 days of paid vacation."

    assert compute_answer_keyword_match(answer, ["20 days", "vacation"]) == 1.0
    assert compute_answer_keyword_match(answer, ["20 days", "sick leave"]) == 0.5
    assert compute_answer_keyword_match(answer, ["unrelated"]) == 0.0


def test_format_results_markdown_includes_all_four_configs():
    sample_results = [
        ConfigResult("basic", 10, 10, 6, 0.6, 0.5, 1.2),
        ConfigResult("+reranking", 10, 10, 7, 0.7, 0.6, 1.5),
        ConfigResult("+hybrid", 10, 10, 8, 0.8, 0.7, 1.3),
        ConfigResult("+reranking+hybrid", 10, 10, 9, 0.9, 0.85, 1.6),
    ]

    md = format_results_markdown("sample.pdf", 42, 10, 4, sample_results)

    for cfg in ("basic", "+reranking", "+hybrid", "+reranking+hybrid"):
        assert f"`{cfg}`" in md
    assert "| Configuration | Retrieval Hit Rate | Answer Keyword Match | Avg Latency (s) |" in md
