# Naive RAG: the simplest version

The most basic RAG search, in 4 short files. Start here before looking at the improved version in `rag_chatbot/`.

| File | Step | What it does |
|---|---|---|
| `ingestion.py` | 1. Read | Reads every PDF (one record per page) and Word file (one record per file) |
| `chunking.py` | 2. Chunk | Cuts each page into pieces of 200 words; neighbouring pieces share 40 words |
| `retriever.py` | 3. Search | Turns the chunks into embeddings, saves them in Chroma, and finds the 3 closest chunks for a question |
| `metrics.py` | 4. Measure | Asks the test questions and calculates 5 standard search metrics (free, no LLM) |

Each file uses the one before it: `retriever.py` → `chunking.py` → `ingestion.py`.

## How to run

From the project folder, with the virtual environment active:

```powershell
cd naive_rag
python ingestion.py     # shows how many files and pages were read
python chunking.py      # shows how many chunks were made, and one example
python retriever.py     # builds the database the first time, then asks for questions
python metrics.py       # scores the search on the test questions
```

The first run of `retriever.py` takes about 1–2 minutes to make the embeddings. After that, the database in `naive_rag/chroma_db/` is reused. To rebuild it, delete that folder.

## What you should see

```
Read 15 files -> 264 pages
Made 875 chunks
```

## Results

Tested with `metrics.py` on the latest test set, `RAG_Eval_Set_v3.jsonl` (100 questions; the 91 that have an answer in the documents are scored). K = 3.

| Metric | Formula (standard) | All 91 questions | 33 plain-text questions |
|---|---|---|---|
| Hit Rate@3 | 1 if at least one relevant chunk is in the top 3 | 0.330 | 0.606 |
| MRR | average of 1 ÷ rank of the first relevant chunk | 0.240 | 0.505 |
| Precision@3 | relevant chunks ÷ chunks retrieved | 0.150 | 0.303 |
| Recall@3 | evidence facts found ÷ all evidence facts | 0.240 | 0.525 |
| Context Precision@3 | Ragas: Σ (Precision@k × v_k) ÷ relevant chunks | 0.237 | 0.497 |

**Why two columns?** A chunk counts as relevant if it contains an evidence sentence from the test set. Many evidence sentences are table rows written as "Column: value; Column: value", and some come from Excel files, which this version doesn't read. The naive chunks hold raw PDF text, so those can't match. The "33 plain-text questions" column is the fairer view of the naive search.

## What's naive about it (and what the improved version fixes)

| Naive version | Problem | Improved version (`rag_chatbot/`) |
|---|---|---|
| Fixed 200-word pieces | A chunk can mix two topics, or cut a table in half | Cuts by headings, keeps whole lines and tables together |
| No Excel files | The Excel rule tables are missing | Reads the Excel rule sheets |
| No clean-up | Table-of-contents pages can rank first | Removes cover pages, contents and duplicates |
| Meaning search only | Misses exact words like "G3" or "Form 16" | Adds keyword search (BM25) |
| Top 3 by meaning | The best chunk is not always first | Adds a re-ranker |
| Old and new rules mixed | Can return 2025 rules | Labels versions and hides old rules |
