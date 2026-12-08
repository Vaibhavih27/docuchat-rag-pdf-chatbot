"""Streamlit web interface for the Chat with your PDF RAG chatbot."""

from dotenv import load_dotenv
import streamlit as st

from rag.chunker import chunk_pages
from rag.llm import (
    MissingAPIKeyError,
    generate_answer,
    get_active_provider_info,
    rewrite_query,
)
from rag.loader import PDFExtractionError, extract_pages_from_pdf
from rag.reranker import Reranker
from rag.summarizer import is_summary_request, summarize_document
from rag.vectorstore import RetrievedChunk, VectorStore

# Load .env variables once at startup.
load_dotenv(override=False)

st.set_page_config(
    page_title="Chat with your PDF",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model and vector database...")
def get_vector_store() -> VectorStore:
    """
    Cache the VectorStore across Streamlit reruns so the SentenceTransformer
    embedding model is only loaded into memory once.
    """
    return VectorStore()


@st.cache_resource(show_spinner="Loading cross-encoder reranker...")
def get_reranker() -> Reranker:
    """Cache the CrossEncoder model across Streamlit reruns."""
    return Reranker()


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def _render_sources(sources: list[dict | RetrievedChunk]) -> None:
    """Display retrieved source chunks in a collapsible expander."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)} retrieved passages)"):
        for idx, src in enumerate(sources, start=1):
            if isinstance(src, RetrievedChunk):
                filename, page, score, text = src.filename, src.page, src.score, src.text
            else:
                filename = src["filename"]
                page = src["page"]
                score = src["score"]
                text = src["text"]

            st.markdown(
                f"**{idx}. `{filename}` — Page {page}** *(score: {score:.2f})*"
            )
            st.caption(text)
            if idx < len(sources):
                st.divider()


def main() -> None:
    _init_session_state()
    vector_store = get_vector_store()

    # --- Sidebar: Uploads, Settings, Knowledge Base Status ---
    with st.sidebar:
        st.header("📄 Document Knowledge Base")

        # Show active LLM provider status without exposing keys.
        provider, model_name, has_valid_key = get_active_provider_info()
        if has_valid_key:
            st.success(f"LLM: **{provider.title()}** (`{model_name}`)")
        else:
            st.error(
                f"Missing API key for **{provider}** (`{model_name}`). "
                "Copy `.env.example` to `.env` and add your API key."
            )

        uploaded_files = st.file_uploader(
            "Upload one or more PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )

        st.subheader("RAG Settings")
        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=200,
            max_value=2000,
            value=500,
            step=50,
            help="Maximum number of characters per text chunk.",
        )
        chunk_overlap = st.slider(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=500,
            value=100,
            step=25,
            help="Overlap between adjacent chunks to preserve context across boundaries.",
        )
        top_k = st.slider(
            "Top-K chunks to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="Number of most similar passages sent to the LLM per question.",
        )
        use_hybrid = st.toggle(
            "Use hybrid search",
            value=True,
            help="Combine keyword search (BM25) with vector search using Reciprocal Rank Fusion.",
        )
        use_reranking = st.toggle(
            "Use reranking",
            value=True,
            help="Retrieve top 20 candidates, then rerank with a cross-encoder to select the best Top-K.",
        )
        use_summarize_mode = st.toggle(
            "Enable summarize mode",
            value=True,
            help="Detect summary/overview questions and summarize the whole document in two stages.",
        )

        invalid_chunk_config = chunk_overlap >= chunk_size
        if invalid_chunk_config:
            st.warning("Chunk overlap must be smaller than chunk size.")

        process_clicked = st.button(
            "Process & Index PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files or invalid_chunk_config,
        )

        if process_clicked and uploaded_files:
            with st.spinner("Extracting text, chunking, and generating embeddings..."):
                total_added = 0
                errors: list[str] = []

                for pdf_file in uploaded_files:
                    try:
                        pages = extract_pages_from_pdf(pdf_file, filename=pdf_file.name)
                        chunks = chunk_pages(
                            pages,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                        added = vector_store.add_chunks(chunks)
                        total_added += added
                    except PDFExtractionError as exc:
                        errors.append(str(exc))
                    except Exception as exc:
                        errors.append(f"Unexpected error processing '{pdf_file.name}': {exc}")

                if total_added > 0:
                    st.success(f"Indexed {total_added} chunks into ChromaDB.")
                for err in errors:
                    st.error(err)

        st.divider()
        indexed_files = vector_store.list_indexed_files()
        chunk_count = vector_store.count()
        st.caption(f"**Indexed chunks:** {chunk_count}")
        if indexed_files:
            st.caption("**Loaded PDFs:**")
            for fname in indexed_files:
                st.caption(f"• {fname}")
        else:
            st.caption("No documents indexed yet.")

        if st.button("Clear / Reset Knowledge Base", use_container_width=True):
            vector_store.clear()
            st.session_state.messages = []
            st.session_state.uploader_key += 1
            st.rerun()

    # --- Main Area: Chat Interface ---
    st.title("Chat with your PDF")
    st.caption(
        "Upload PDF documents in the sidebar, then ask questions. "
        "Answers are grounded strictly in your uploaded documents."
    )

    # Render conversation history.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("rewritten_query"):
                st.caption(f"Searched as: *{message['rewritten_query']}*")
            if message["role"] == "assistant" and message.get("sources"):
                _render_sources(message["sources"])

    # Handle new user question.
    if prompt := st.chat_input("Ask a question about your PDFs..."):
        if vector_store.count() == 0:
            st.warning("Please upload and process at least one PDF in the sidebar first.")
            return

        # Display the user's message immediately.
        with st.chat_message("user"):
            st.markdown(prompt)

        # Pass prior messages (excluding the current prompt) as chat history.
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        with st.chat_message("assistant"):
            run_summarize = use_summarize_mode and is_summary_request(prompt)
            spinner_msg = (
                "Summarizing full document in two stages..."
                if run_summarize
                else "Searching documents and generating answer..."
            )
            with st.spinner(spinner_msg):
                try:
                    rewritten_to_display: str | None = None
                    if run_summarize:
                        all_chunks = vector_store.get_all_chunks()
                        answer, retrieved_chunks = summarize_document(
                            question=prompt,
                            chunks=all_chunks,
                        )
                    else:
                        # Rewrite follow-up questions into standalone queries when history exists.
                        search_query = (
                            rewrite_query(prompt, chat_history=prior_history)
                            if prior_history
                            else prompt
                        )
                        if search_query.strip().lower() != prompt.strip().lower():
                            rewritten_to_display = search_query

                        # Fetch 20 candidates when reranking is ON, otherwise just top_k.
                        candidate_k = 20 if use_reranking else top_k
                        if use_hybrid:
                            candidates = vector_store.hybrid_query(
                                search_query, top_k=candidate_k
                            )
                        else:
                            candidates = vector_store.query(
                                search_query, top_k=candidate_k
                            )

                        # Rerank the candidate pool down to top_k when reranking is ON.
                        if use_reranking:
                            retrieved_chunks = get_reranker().rerank(
                                search_query, candidates, top_k=top_k
                            )
                        else:
                            retrieved_chunks = candidates

                        answer = generate_answer(
                            question=prompt,
                            chunks=retrieved_chunks,
                            chat_history=prior_history,
                        )
                    st.markdown(answer)
                    if rewritten_to_display:
                        st.caption(f"Searched as: *{rewritten_to_display}*")
                    _render_sources(retrieved_chunks)

                    # Save turn to session history only after a successful response.
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "rewritten_query": rewritten_to_display,
                            "sources": [
                                {
                                    "filename": c.filename,
                                    "page": c.page,
                                    "score": c.score,
                                    "text": c.text,
                                }
                                for c in retrieved_chunks
                            ],
                        }
                    )
                except MissingAPIKeyError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Failed to generate answer: {exc}")


if __name__ == "__main__":
    main()
