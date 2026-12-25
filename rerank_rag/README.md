# Version 3: Hybrid search + re-ranking

The third version. It's the same 4 files as `hybrid_rag/`, with **one new step**: re-ranking.

| File | Step | What changed from hybrid |
|---|---|---|
| `ingestion.py` | 1. Read | Nothing (PDF, Word and Excel, with tables) |
| `chunking.py` | 2. Chunk | Nothing (whole lines, up to 150 words) |
| `retriever.py` | 3. Search | **New:** hybrid search gives 20 candidates → a re-ranker re-orders them → top 3 |
| `metrics.py` | 4. Measure | Nothing: **the same file** as naive and hybrid, so the scores can be compared fairly |

## Why re-rank?

The hybrid search often **finds** the right chunk, but puts it at place 4–20 instead of the top 3.
The problem is the **order**, not the finding.

## How it works

```
question
   │
   ▼
1. Hybrid search (fast)      meaning + keywords, joined with RRF  → 20 candidates
   │
   ▼
2. Re-rank (slower, smarter)  a CrossEncoder reads the question and
                              each candidate TOGETHER and scores it  → best 3
```

| | Embedding model (step 1) | CrossEncoder (step 2) |
|---|---|---|
| Reads | the question and each chunk **separately** | the question and a chunk **together** |
| Speed | fast: chunks are turned into numbers once, in advance | slow: it reads every (question, chunk) pair |
| Used on | all chunks | only the 20 candidates |

The re-ranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`. It is free and runs on your laptop.

**Why are some scores negative?** The re-ranker gives raw scores, not percentages. They can be below zero. Only the **order** matters: a higher score means more relevant.

## How to run

```powershell
cd rerank_rag
python ingestion.py     # about 5 minutes: finding tables in PDFs is slow
python chunking.py
python retriever.py     # builds the database the first time (about 5 minutes), then asks for questions
python metrics.py       # scores the search on the test questions
```
The database is saved in `rerank_rag/chroma_db/`. To rebuild it, delete that folder.

## Results: naive vs hybrid vs re-rank

The test set is `RAG_Eval_Set_v3.jsonl`: 100 questions, of which the 91 that have an answer in the documents are scored.
All 3 versions read **the same text** (the same `ingestion.py`) and use the same `metrics.py`.

**Top 3 chunks (K = 3)**

| Metric | Naive | Hybrid | **Hybrid + re-rank** |
|---|---|---|---|
| Hit Rate@3 | 0.495 | 0.571 | **0.747** |
| MRR | 0.397 | 0.458 | **0.590** |
| Precision@3 | 0.212 | 0.256 | **0.330** |
| Recall@3 | 0.421 | 0.495 | **0.634** |
| Context Precision@3 | 0.388 | 0.463 | **0.587** |
| Search time per question | 0.06 s | 0.07 s | **1.4 s** |

**Top 6 chunks (K = 6)**

| Metric | Naive | Hybrid | **Hybrid + re-rank** |
|---|---|---|---|
| Hit Rate@6 | 0.736 | 0.769 | **0.868** |
| MRR | 0.450 | 0.503 | **0.615** |
| Precision@6 | 0.170 | 0.192 | **0.216** |
| Recall@6 | 0.648 | 0.690 | **0.775** |
| Context Precision@6 | 0.428 | 0.484 | **0.585** |

(Naive uses 200-word chunks with a 100-word overlap. Times were measured on a laptop CPU.)

**What this shows:**
- Re-ranking gives the **biggest jump** of all the versions: Hit Rate@3 goes from 0.571 to 0.747.
- MRR and Context Precision rise the most. Those are the "is the right chunk at the top?" metrics, which is exactly what re-ranking fixes.
- **The cost is time:** about 1.4 seconds per question instead of 0.07, because the re-ranker reads 20 pairs. That's still fine for a chatbot. A GPU, or fewer candidates (for example 10), makes it faster.

## Still not handled (next steps)

- **Old and new policy versions** are not labelled, so 2025 rules can still appear.
- **Multi-part questions** are searched as one question. Splitting them into several searches would help.
- **No answer step:** this version only searches. Generating answers needs an LLM.
