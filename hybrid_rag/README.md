# Hybrid RAG: tables + hybrid search

The second version. It's the same 4 files as `naive_rag/`, with two improvements:

1. **Tables are read properly** (PDF and Word). Each table row becomes one line that carries its column names.
2. **Hybrid search:** meaning search **plus** keyword search (BM25), joined with RRF.

| File | Step | What changed from naive |
|---|---|---|
| `ingestion.py` | 1. Read | Finds tables in PDFs (`find_tables`) and Word files, and turns each row into a self-describing line. Text and tables stay in reading order. |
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

| Metric | Naive | **Hybrid** | Change |
|---|---|---|---|
| Hit Rate@3 | 0.330 | **0.527** | +0.197 |
| MRR | 0.240 | **0.407** | +0.167 |
| Precision@3 | 0.150 | **0.245** | +0.095 |
| Recall@3 | 0.240 | **0.445** | +0.205 |
| Context Precision@3 | 0.237 | **0.413** | +0.176 |

On the 33 questions whose evidence is plain text (no tables, no Excel):

| Metric | Naive | **Hybrid** |
|---|---|---|
| Hit Rate@3 | 0.606 | **0.636** |
| MRR | 0.505 | **0.510** |
| Recall@3 | 0.525 | **0.626** |
| Context Precision@3 | 0.497 | **0.520** |

**What this shows:**
- The biggest gain is on **table questions**. Table rows can now be found and matched, because each row keeps its column names.
- On plain-text questions, the gain is smaller but still positive. That's the hybrid search and the cleaner chunks.
- Both changes were made together, so this test doesn't separate how much each one helped.

## Still not handled (next steps)

- **Excel files** are not read yet (16 evidence facts come from Excel).
- **No re-ranker:** the best chunk is not always first (MRR 0.41).
- **Old and new policy versions** are not labelled, so 2025 rules can still appear.
- **No answer step:** this version only searches. Generating answers needs an LLM.
