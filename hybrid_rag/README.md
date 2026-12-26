# Hybrid RAG: tables + hybrid search

The second version. It's the same 4 files as `naive_rag/`, with two improvements:

1. **Tables are read properly** (PDF, Word and Excel). Each table row becomes one line that carries its column names. *(naive_rag now uses the same `ingestion.py`.)*
2. **Hybrid search:** meaning search **plus** keyword search (BM25), joined with RRF.

| File | Step | What changed from naive |
|---|---|---|
| `ingestion.py` | 1. Read | Finds tables in PDFs (`find_tables`), Word files and Excel policy sheets, and turns each row into a self-describing line. Text and tables stay in reading order. Excel sheets with employee names are skipped (personal data). |
| `chunking.py` | 2. Chunk | Packs **whole lines** (up to 150 words), so a table row is never cut in half. Adds the document name on top. Skips table-of-contents lines. |
| `retriever.py` | 3. Search | Meaning search (top 20) + BM25 keyword search (top 20), joined with Reciprocal Rank Fusion → top 3 |
| `metrics.py` | 4. Measure | **The same file** as in `naive_rag/`, so the scores can be compared fairly |

## How a table becomes text

```
Leave type          | Annual entitlement | Carry forward
Casual Leave (CL)   | 8 days             | No
```
becomes:
```
Leave type: Casual Leave (CL); Annual entitlement: 8 days; Carry forward: No
```
- 2-column tables (label + value) become `label: value`.
- 1-column boxes (notes, tips) keep their text.

## How hybrid search works

| Search | Good at | Example |
|---|---|---|
| Meaning (embeddings) | The same idea in other words | "time off" finds "leave" |
| Keywords (BM25) | Exact words, codes and numbers | "G3", "Form 16", "TN-HR-POL-002" |

**RRF (Reciprocal Rank Fusion):** each chunk gets `1 / (60 + place)` points from each list, and the chunk with the most points wins. It only uses the *places*, so the two different kinds of scores don't need to be compared.

## How to run

```powershell
cd hybrid_rag
python ingestion.py     # about 5 minutes: finding tables in PDFs is slow (about 1 second per page)
python chunking.py
python retriever.py     # builds the database the first time (about 5 minutes), then asks for questions
python metrics.py       # scores the search on the test questions
```
The database is saved in `hybrid_rag/chroma_db/`. To rebuild it, delete that folder.

## Results: naive vs hybrid

The same test set (`RAG_Eval_Set_v3.jsonl`, the 91 answerable questions), the same metrics file, and K = 3 for both.
Both versions now read **the same text** (same `ingestion.py`: PDF, Word and Excel, with tables),
so the difference below comes only from **chunking and search**.

| Metric | Naive | **Hybrid** | Change |
|---|---|---|---|
| Hit Rate@3 | 0.495 | **0.571** | +0.076 |
| MRR | 0.397 | **0.458** | +0.061 |
| Precision@3 | 0.212 | **0.256** | +0.044 |
| Recall@3 | 0.421 | **0.495** | +0.074 |
| Context Precision@3 | 0.388 | **0.463** | +0.075 |

**What this shows:**
- Whole-line chunks + hybrid search beat word-window chunks + meaning search on every metric.
- Reading tables and Excel was the biggest single gain: it lifted naive from 0.330 to 0.495 Hit Rate.

## Still not handled (next steps)

- **No re-ranker:** the best chunk is not always first (MRR 0.46).
- **Old and new policy versions** are not labelled, so 2025 rules can still appear.
- **No answer step:** this version only searches. Generating answers needs an LLM.
