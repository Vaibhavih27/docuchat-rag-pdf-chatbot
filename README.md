
# 📄 Chat with your PDF (RAG Chatbot)

**Live demo:** https://docuchat-rag-pdf-chatbot-v3xeer6yhj7vhrbhnk3txb.streamlit.app/

A clean, modular **Retrieval-Augmented Generation (RAG)** web application built with Python, Streamlit, ChromaDB, Sentence-Transformers, and configurable LLM backends (**Google Gemini** or **Anthropic Claude**).

Users can upload one or more PDF documents, ask natural-language questions (including multi-turn follow-ups), and receive answers strictly grounded in the uploaded documents—complete with expandable source citations showing the exact filename, page number, and passage.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Document Ingestion"]
        A["PDF Upload(s)"] --> B["pypdf Loader<br/>(page-by-page + metadata)"]
        B --> C["Overlapping Chunker<br/>(size & overlap)"]
        C --> D["all-MiniLM-L6-v2<br/>(local embeddings)"]
        D --> E[("ChromaDB<br/>Persistent Vector Store")]
    end

    subgraph QA["2. Question Answering"]
        F["User Question +<br/>Recent Chat History"] --> G["all-MiniLM-L6-v2 + BM25<br/>(hybrid search via RRF)"]
        G --> E
        E -->|"Top 20 Candidates"| R["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
        R -->|"Best Top-K Chunks<br/>(filename, page, score)"| H["Grounded System Prompt"]
        F --> H
        H --> I["LLM API<br/>(Gemini or Claude)"]
        I --> J["Grounded Answer +<br/>Expandable Sources"]
    end
```

---

## Features

- **Multi-PDF Support**: Upload and query across multiple PDF documents in one knowledge base.
- **Source Citations**: Every answer includes an expandable **Sources** section listing each retrieved passage, its source filename, page number, and cosine similarity score.
- **Grounded Prompting**: Instructs the LLM to answer *only* from retrieved context and respond with `"I don't know based on the provided documents."` when the answer isn't present.
- **Multi-Turn Chat History & Query Rewriting**: Passes recent conversation turns to the LLM and rewrites follow-up questions into standalone queries before retrieval (with automatic fallback on API errors).
- **Configurable LLM Provider**: Switch between **Gemini** and **Claude** via `.env` with zero code changes.
- **Local Embeddings + Persistent Vector DB**: Uses `all-MiniLM-L6-v2` locally (no embedding API cost) and persists vectors in ChromaDB on disk.
- **Hybrid Search (BM25 + Vector Search)**: Combines exact keyword matching (`rank_bm25`) with semantic vector search using **Reciprocal Rank Fusion (RRF)**—toggleable in the sidebar.
- **Cross-Encoder Reranking**: Optionally retrieves top 20 candidates and reranks them with `cross-encoder/ms-marco-MiniLM-L-6-v2` before sending the best `top_k` to the LLM.
- **Two-Stage Summarize Mode**: Automatically detects summary/overview requests (`"summarize"`, `"overview"`, `"summary"`) when enabled in the sidebar, summarizes chunks in groups first, and combines them into a full-document summary.
- **Tunable RAG Controls**: Sidebar sliders for `chunk_size`, `chunk_overlap`, and `top_k`, toggles for hybrid search, reranking, and summarize mode, plus a **Clear / Reset Knowledge Base** button.
- **Clear Error Handling**: Helpful UI feedback for empty PDFs, scanned/image-only PDFs with no selectable text, invalid chunk settings, and missing API keys.

---

## Project Structure

```text
chat-with-your-pdf/
├── app.py                  # Streamlit UI & chat state management
├── rag/
│   ├── __init__.py
│   ├── loader.py           # Page-by-page PDF extraction using pypdf
│   ├── chunker.py          # Overlapping character splitter with boundary snapping
│   ├── vectorstore.py      # Local embeddings, ChromaDB, and BM25 + RRF hybrid search
│   ├── reranker.py         # Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
│   ├── summarizer.py       # Keyword detection and two-stage document summarization
│   └── llm.py              # Configurable Gemini / Claude API wrapper
├── tests/
│   ├── test_chunker.py     # Chunking, overlap, and parameter validation tests
│   ├── test_eval.py        # Evaluation scoring and prerequisite checks
│   ├── test_loader.py      # Empty / scanned / invalid PDF handling tests
│   ├── test_query_rewrite.py # Follow-up query rewriting and fallback tests
│   ├── test_retrieval.py   # End-to-end embedding, hybrid, reranking, and reset tests
│   └── test_summarizer.py  # Summarize-mode detection and two-stage pipeline tests
├── eval/
│   ├── eval_questions.json # Template evaluation dataset (question, keywords, page)
│   └── run_eval.py         # Benchmarks basic, +reranking, +hybrid, +reranking+hybrid
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Prerequisites
- Python **3.10+**
- A **Google Gemini** API key or an **Anthropic Claude** API key

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and add your API key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env`:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_actual_key_here
```
*(Or set `LLM_PROVIDER=claude` and provide `ANTHROPIC_API_KEY`.)*

### 5. Run the App
```bash
streamlit run app.py
```

### 6. Run Tests
```bash
pytest
```

### 7. Run Retrieval Evaluation (Optional)
1. Place a test PDF inside the `eval/` folder.
2. Fill in `eval/eval_questions.json` with your test questions, `expected_keywords`, and `expected_page`.
3. Run the benchmark across all 4 retrieval configurations (`basic`, `+reranking`, `+hybrid`, `+reranking+hybrid`):
```bash
python eval/run_eval.py
```
Results are printed as a table in the terminal and saved to `eval/results.md`.

---

## How RAG Works Here

1. **Extract with Metadata (`rag/loader.py`)**: Each uploaded PDF is read page by page via `pypdf`. Every page keeps its `filename` and 1-based `page` number so answers can be traced back to exact pages.
2. **Split with Overlap (`rag/chunker.py`)**: Long pages are split into smaller chunks (default `500` characters) with `100` characters of overlap so ideas that cross a boundary aren't cut in half. The splitter snaps back to nearby whitespace/newlines so words stay intact.
3. **Embed & Index (`rag/vectorstore.py`)**: Each chunk is converted into a 384-dimensional dense vector using `sentence-transformers` (`all-MiniLM-L6-v2`) and upserted into a persistent ChromaDB collection configured with cosine similarity. An in-memory BM25 keyword index is rebuilt alongside it.
4. **Query Rewriting & Retrieve/Rerank (`rag/llm.py`, `rag/vectorstore.py`, `rag/reranker.py`)**: If chat history exists, follow-up questions are rewritten into standalone queries before retrieval (skipping on the first turn and falling back to the original question on API errors). Hybrid search then runs vector search + BM25, fuses them via RRF, and (when reranking is enabled) passes the top 20 candidates through `cross-encoder/ms-marco-MiniLM-L-6-v2` to keep the best `top_k` passages.
5. **Grounded Generation (`rag/llm.py`)**: The retrieved passages, recent chat turns, and the user's question are sent to Gemini or Claude with a strict system prompt requiring answers to stay grounded in the provided passages.
6. **Two-Stage Summarize Mode (`rag/summarizer.py`)**: Normal top-K retrieval only sees a few chunks, which misses most of a long PDF. When **Enable summarize mode** is ON and a question contains `"summarize"`, `"overview"`, or `"summary"`, the app reads all stored chunks in page order, summarizes them in groups (Stage 1), and combines those group summaries into a final whole-document answer (Stage 2).

### How Hybrid Search Works & Its Limitations

**How it works:**
- **Dense vector search** (ChromaDB + `all-MiniLM-L6-v2`) captures semantic meaning and paraphrases (e.g., matching *"annual leave"* to *"paid vacation"*).
- **Keyword search** (`BM25Okapi` via `rank_bm25`) excels at exact tokens that embeddings often blur—such as error codes (`XJ-9042`), product names, acronyms, numbers, and dates.
- **Reciprocal Rank Fusion (RRF)** merges both ranked lists without needing to calibrate raw cosine scores against raw BM25 scores:
  $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{vector}}(d)} + \frac{1}{k + \text{rank}_{\text{BM25}}(d)} \quad (k = 60)$$
  Chunks ranked near the top by *both* retrievers receive the highest fused score. When **Use reranking** is also ON, hybrid search supplies the top 20 candidates and the cross-encoder selects the final `top_k`.

**Limitations:**
- **In-memory BM25 index**: Unlike ChromaDB, `rank_bm25` is rebuilt in memory from ChromaDB on startup, after indexing new PDFs, and on reset—which is fast for small/medium PDFs, but doesn't scale as cleanly to tens of thousands of chunks.
- **Simple tokenization**: Lowercase `\w+` regex tokenization does not perform stemming, lemmatization, or typo tolerance (e.g., *"running"* vs. *"run"* are treated as different tokens by BM25).
- **Equal weighting in RRF**: Standard RRF treats vector rank and BM25 rank equally; queries that are purely conceptual or purely exact-match might benefit from tuned weights.
- **Tiny collections**: With only 1–2 chunks in the database, BM25 IDF values can be zero or negative, making keyword scores less informative until more chunks are indexed.

---

## Screenshots

![Answer with sources](screenshots/answer.png)
![Out-of-scope question](screenshots/idk.png)
![Follow-up question rewritten into a standalone query](screenshots/followup.png)
---

## Future Improvements

- **LLM-as-a-Judge Evaluation**: Extend `eval/run_eval.py` with **RAGAS** or **TruLens** metrics (*Faithfulness*, *Context Precision*, and *Answer Relevance*) beyond keyword/page matching.
- **Weighted / Learned Sparse Retrieval**: Tune RRF weights or upgrade BM25 to SPLADE for learned term expansion.
- **OCR Fallback**: Integrate `pytesseract` or a multimodal parser for scanned/image-only PDFs.

## Evaluation

Evaluated on one research paper (90 chunks) with 12 questions
(answer generation tested on 8). Top-K = 4.

| Configuration | Retrieval Hit Rate | Answer Keyword Match | Avg Latency |
|---|---|---|---|
| basic | 75.0% (9/12) | 62.5% (5/8) | 1.11 s |
| + reranking | 100% (12/12) | 100% (8/8) | 1.59 s |
| + hybrid | 91.7% (11/12) | 87.5% (7/8) | 1.10 s |
| + reranking + hybrid | 100% (12/12) | 87.5% (7/8) | 1.48 s |

**Finding:** Cross-encoder reranking gave the largest improvement.
**Limitation:** small test set (1 document, 12 questions); results may differ on other documents.

