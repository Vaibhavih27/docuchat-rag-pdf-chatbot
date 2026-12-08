"""Configurable LLM wrapper supporting Google Gemini and Anthropic Claude."""

import os

from anthropic import Anthropic
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.vectorstore import RetrievedChunk

DEFAULT_GEMINI_MODEL = ""
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-20250514"

# Keep only the last few conversation turns so prompts stay focused and within token limits.
MAX_HISTORY_TURNS = 3

SYSTEM_PROMPT = """You are a helpful document Q&A assistant.
Answer the user's question using ONLY the provided document context.

Rules:
1. Ground every claim strictly in the provided context passages.
2. If the answer is not present in the context, say "I don't know based on the provided documents."
3. Do not invent facts or use outside knowledge.
4. When relevant, mention the source filename and page number."""

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone search queries.
Given recent conversation turns and a follow-up question, rewrite the follow-up so it makes complete sense without the chat history.

Rules:
1. Preserve the user's intent and specific terms from the conversation.
2. If the question is already standalone, return it as-is.
3. Return ONLY the rewritten question, with no quotes or explanation."""


class MissingAPIKeyError(Exception):
    """Raised when the selected LLM provider is missing a valid API key."""


def _get_provider_config(provider: str | None = None) -> tuple[str, str, str]:
    """
    Read provider, API key, and model name from environment variables.

    Returns:
        (provider_name, api_key, model_name)
    """
    load_dotenv(override=False)

    selected = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()

    if selected == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is missing. Add your key to the .env file "
                "(or set LLM_PROVIDER=claude with ANTHROPIC_API_KEY)."
            )
        model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        return "gemini", api_key, model

    if selected == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key or api_key == "your_anthropic_api_key_here":
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is missing. Add your key to the .env file "
                "(or set LLM_PROVIDER=gemini with GEMINI_API_KEY)."
            )
        model = os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL
        return "claude", api_key, model

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected}'. Choose 'gemini' or 'claude' in .env."
    )


def get_active_provider_info() -> tuple[str, str, bool]:
    """
    Return (provider, model_name, has_valid_key) for UI status display.
    Never exposes the actual API key.
    """
    load_dotenv(override=False)
    selected = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    try:
        provider, _, model = _get_provider_config(selected)
        return provider, model, True
    except MissingAPIKeyError:
        model = (
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            if selected == "gemini"
            else os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
        )
        return selected, model, False
    except ValueError:
        return selected, "unknown", False


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into clearly labeled source blocks for the LLM."""
    if not chunks:
        return "No relevant context was retrieved from the documents."

    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {idx} | File: {chunk.filename} | Page: {chunk.page}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _trim_history(
    chat_history: list[dict] | None,
    max_turns: int = MAX_HISTORY_TURNS,
) -> list[dict[str, str]]:
    """Keep the most recent user/assistant turns for multi-turn follow-up questions."""
    if not chat_history:
        return []

    recent = chat_history[-(max_turns * 2) :]
    cleaned: list[dict[str, str]] = []
    for msg in recent:
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def _build_current_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_text = _format_context(chunks)
    return (
        f"Document Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer based strictly on the Document Context above:"
    )


def _call_gemini(
    api_key: str,
    model_name: str,
    history: list[dict[str, str]],
    current_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    client = genai.Client(api_key=api_key)

    contents: list[types.Content] = []
    for msg in history:
        # Gemini uses "model" instead of "assistant" for previous AI replies.
        gemini_role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=current_prompt)],
        )
    )

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        ),
    )
    return (response.text or "").strip() or "I don't know based on the provided documents."


def _call_claude(
    api_key: str,
    model_name: str,
    history: list[dict[str, str]],
    current_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    client = Anthropic(api_key=api_key)

    messages = [{"role": msg["role"], "content": msg["content"]} for msg in history]
    messages.append({"role": "user", "content": current_prompt})

    response = client.messages.create(
        model=model_name,
        max_tokens=1024,
        temperature=0.2,
        system=system_prompt,
        messages=messages,
    )

    text_parts = [
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ]
    return "\n".join(text_parts).strip() or "I don't know based on the provided documents."


def rewrite_query(
    question: str,
    chat_history: list[dict] | None = None,
    provider: str | None = None,
) -> str:
    """
    Rewrite a follow-up question into a standalone search query using recent chat turns.

    Skips calling the LLM when there is no chat history, and falls back to the
    original question if the LLM call fails (e.g., 429 or 503 errors).
    """
    history = _trim_history(chat_history)
    if not history or not question.strip():
        return question

    history_lines = [
        f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
        for msg in history
    ]
    rewrite_prompt = (
        "Recent conversation:\n"
        + "\n".join(history_lines)
        + f"\n\nFollow-up question: {question}\n\nStandalone question:"
    )

    try:
        selected_provider, api_key, model_name = _get_provider_config(provider)
        if selected_provider == "gemini":
            rewritten = _call_gemini(
                api_key,
                model_name,
                history=[],
                current_prompt=rewrite_prompt,
                system_prompt=REWRITE_SYSTEM_PROMPT,
            )
        else:
            rewritten = _call_claude(
                api_key,
                model_name,
                history=[],
                current_prompt=rewrite_prompt,
                system_prompt=REWRITE_SYSTEM_PROMPT,
            )

        cleaned = rewritten.strip().strip('"').strip("'")
        return cleaned or question
    except Exception:
        # Never block retrieval if query rewriting hits a transient API error.
        return question


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    chat_history: list[dict] | None = None,
    provider: str | None = None,
) -> str:
    """
    Generate a grounded answer from retrieved chunks and recent chat history.

    Args:
        question: The user's current question.
        chunks: Top-k chunks retrieved from ChromaDB.
        chat_history: Previous chat messages (list of dicts with 'role' and 'content').
        provider: Optional override ('gemini' or 'claude'); defaults to LLM_PROVIDER in .env.

    Returns:
        The model's answer string.
    """
    selected_provider, api_key, model_name = _get_provider_config(provider)
    history = _trim_history(chat_history)
    current_prompt = _build_current_user_prompt(question, chunks)

    if selected_provider == "gemini":
        return _call_gemini(api_key, model_name, history, current_prompt)
    return _call_claude(api_key, model_name, history, current_prompt)
