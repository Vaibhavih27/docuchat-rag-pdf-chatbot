# RAG Evaluation Results

- **PDF evaluated:** `floating_drug_paper.pdf.pdf`
- **Indexed chunks:** 90
- **Retrieval questions tested:** 12
- **Answer generation questions tested:** 8
- **Top-K:** 4

| Configuration | Retrieval Hit Rate | Answer Keyword Match | Avg Latency (s) |
| --- | --- | --- | --- |
| `basic` | 75.0% (9/12) | 62.5% (8q) | 1.11 |
| `+reranking` | 100.0% (12/12) | 100.0% (8q) | 1.59 |
| `+hybrid` | 91.7% (11/12) | 87.5% (8q) | 1.10 |
| `+reranking+hybrid` | 100.0% (12/12) | 87.5% (8q) | 1.48 |
