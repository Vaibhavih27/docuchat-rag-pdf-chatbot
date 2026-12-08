"""Unit tests for follow-up query rewriting and fallback handling."""

from rag import llm


def test_rewrite_query_skips_llm_when_no_history(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM should not be called when chat history is empty.")

    monkeypatch.setattr(llm, "_get_provider_config", fail_if_called)

    assert llm.rewrite_query("What are the doses?", chat_history=None) == "What are the doses?"
    assert llm.rewrite_query("What are the doses?", chat_history=[]) == "What are the doses?"


def test_rewrite_query_uses_history_with_mocked_llm(monkeypatch):
    captured = {}

    def fake_config(provider=None):
        return ("gemini", "fake-key", "fake-model")

    def fake_gemini(api_key, model_name, history, current_prompt, system_prompt=llm.SYSTEM_PROMPT):
        captured["prompt"] = current_prompt
        captured["system_prompt"] = system_prompt
        return '"What is the swelling index of formulation F2?"'

    monkeypatch.setattr(llm, "_get_provider_config", fake_config)
    monkeypatch.setattr(llm, "_call_gemini", fake_gemini)

    history = [
        {"role": "user", "content": "Which formulation showed the best results?"},
        {"role": "assistant", "content": "Formulation F2 showed the best results."},
    ]

    rewritten = llm.rewrite_query("What is its swelling index?", chat_history=history)

    assert rewritten == "What is the swelling index of formulation F2?"
    assert "Formulation F2" in captured["prompt"]
    assert "What is its swelling index?" in captured["prompt"]


def test_rewrite_query_falls_back_to_original_on_llm_error(monkeypatch):
    def fake_config(provider=None):
        return ("gemini", "fake-key", "fake-model")

    def fake_failing_gemini(*args, **kwargs):
        raise RuntimeError("503 Service Unavailable")

    monkeypatch.setattr(llm, "_get_provider_config", fake_config)
    monkeypatch.setattr(llm, "_call_gemini", fake_failing_gemini)

    history = [
        {"role": "user", "content": "Tell me about F2."},
        {"role": "assistant", "content": "F2 has a 41-second lag time."},
    ]

    result = llm.rewrite_query("What about its swelling index?", chat_history=history)
    assert result == "What about its swelling index?"
