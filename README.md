# RAG Implementation: Naive vs Hybrid vs Re-rank

An HR chatbot for the (fictional) company **TechNova Solutions**, built 3 ways so they can be compared side by side
on the same documents, the same test questions and the same standard metrics.

| Method | Chunking | Search |
|---|---|---|
| **1. Naive RAG** | every 200 words (40-word overlap) | meaning search (embeddings) |
| **2. Hybrid RAG** | whole lines, up to 150 words (a table row is never cut) | meaning search + keyword search (BM25), joined with RRF |
| **3. Re-rank RAG** | the same as hybrid | hybrid search → 20 candidates → a CrossEncoder re-orders them |

All 3 read the documents the same way: PDF, Word and Excel, with **tables turned into readable lines**
(`Leave type: Casual Leave; Annual entitlement: 8 days`).

## Results

91 test questions that have an answer in the documents (`RAG_Eval_Set_v3.jsonl`). Search only, no LLM.

| Metric @ top 3 | Naive | Hybrid | **Re-rank** |
|---|---|---|---|
| Hit Rate | 0.495 | 0.571 | **0.747** |
| MRR | 0.397 | 0.458 | **0.590** |
| Precision | 0.212 | 0.256 | **0.330** |
| Recall | 0.421 | 0.495 | **0.634** |
| Context Precision | 0.388 | 0.463 | **0.587** |
| Search time per question | ~0.07 s | ~0.1 s | ~1.6 s |


| Metric @ top 6 | Naive | Hybrid | **Re-rank** |
|---|---|---|---|
| Hit Rate | 0.736 | 0.769 | **0.868** |
| MRR | 0.450 | 0.503 | **0.615** |
| Precision | 0.170 | 0.192 | **0.216** |
| Recall | 0.648 | 0.690 | **0.775** |
| Context Precision | 0.428 | 0.484 | **0.585** |

With the top 6 chunks, re-rank finds the answer for **86.8%** of the questions.
Hit Rate and Recall go up with more chunks; Precision goes down, because more of the 6 places are filled with chunks that don't contain the evidence.
Re-ranking gives the biggest gain; the cost is a slower search. Times were measured on a laptop CPU.

## The app

```powershell
cd rag_comparison
streamlit run app.py
```

| Page | What you see |
|---|---|
| **Documents** | All files, with page and chunk counts. Open any PDF page, the Word text, or the Excel policy sheets. |
| **Chunks** | The chunks of each method, with a filter by document and text. |
| **Ask** | Ask a question: each method shows its retrieved chunks (with scores) and its answer. |
| **Evaluation** | The metrics of the 3 methods in a table and a chart, by question type, and question by question. |

The first start takes about 5 minutes: the documents are read and the embeddings are made once, then saved.

## Project structure

```
rag_comparison/
  ingestion.py     1. read PDF, Word and Excel files (the same for all methods)
  vector_store.py  the embedding model and the Chroma database (shared)
  naive_rag.py     method 1: 200-word chunks + meaning search
  hybrid_rag.py    method 2: whole-line chunks + meaning + keyword search (RRF)
  rerank_rag.py    method 3: hybrid search + CrossEncoder re-ranking
  answer.py        the LLM answer (Gemini), the same prompt for every method
  evaluate.py      5 standard metrics for all methods -> results/metrics.json
  app.py           the Streamlit app
RAG_Eval_Set_v3.jsonl                  the 100 test questions
TechNova_Employee_Chatbot_Dataset/     the documents
```

## Setup

```powershell
python -m venv ragenv
ragenv\Scripts\activate
pip install -r requirements.txt
```
For answers, create a file named `.env` in the project folder with `GEMINI_API_KEY=your-key`.
Without it, the app still shows the retrieved chunks and the evaluation.

To score the methods again: `cd rag_comparison` then `python evaluate.py` (about 5 minutes).

## Metrics (standard formulas)

| Metric | Formula |
|---|---|
| Hit Rate@K | 1 if at least one relevant chunk is in the top K |
| MRR | average of 1 ÷ place of the first relevant chunk |
| Precision@K | relevant chunks ÷ K |
| Recall@K | evidence facts found ÷ all evidence facts |
| Context Precision@K | Ragas: Σ (Precision@k × v_k) ÷ relevant chunks |

A chunk is relevant if it contains an evidence sentence from the test set.

## Branches

| Branch | What's in it |
|---|---|
| `main` | this comparison of the 3 methods, with the app |
| `naive-rag` | method 1 on its own |
| `hybrid-rag` | method 2 on its own |
| `rerank-rag` | method 3 on its own |
| `learning-rag-from-scratch` | the original step-by-step project (Steps 1–9: ingestion to cloud deployment) |

All names, figures and records in the documents are fictional.
