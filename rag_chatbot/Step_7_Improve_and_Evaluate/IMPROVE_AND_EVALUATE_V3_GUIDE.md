# Version 3: Improve the RAG and Evaluate It (Step by Step)

Version 2 reads your PDFs and Word files well. But the **search** still misses facts, and Gemini gets a lot of text it doesn't need. This guide fixes both, and **measures every change**.

**What you get (measured on `RAG_Test_Questions_All_Documents.jsonl`: 100 questions about the PDF and Word files):**

| | v2 (today) | v3 |
|---|---|---|
| All facts found (hit rate) | 68% | **80%** |
| First useful chunk is near the top (MRR) | 0.625 | **0.782** |
| Chunks that contain a needed fact | 15% | **27%** |
| Words sent to Gemini per question | 536 | **373** |
| Excel rules (holidays, grades, overtime) | Not included | **Included** |

Both columns use at most 6 chunks per question. These are **search** scores. You measure the answers yourself in Step 6, because that needs your Gemini key.

---

## 0. The golden rule

> **Change ONE thing → measure → keep it only if it helps.**

Your v2 files and the `technova_v2` collection stay as they are. If something goes wrong, you can always go back.

---

## 1. All the strategies, and which ones we use

| Strategy | What it does, in simple words | Use it? |
|---|---|---|
| Split by headings + context header | One chunk = one topic, and it says where it comes from | ✅ Keep (v2) |
| Hide old 2025 rules | Old rules appear only when the user asks for them | ✅ Keep (v2) |
| **Smaller chunks** | 80 words instead of 200, so a chunk has one clear topic | ✅ Step 1 |
| **Clean-up** | Removes repeated chunks and cover pages | ✅ Step 1 |
| **Excel rules** | Adds holidays, grades, tax slabs and overtime rules | ✅ Step 1 |
| **Hybrid search** | Searches by meaning **and** by exact words | ✅ Step 3 |
| **Re-ranking** | A small model reads the 20 best chunks and sorts them again | ✅ Step 3 |
| **Score cut-off** | Throws away weak chunks | ✅ Step 3 |
| **Query rewriting and splitting** | Turns a tricky question into 1 to 3 clear searches | ✅ Step 5 |
| **Chat history** | Understands "and for interns?" | ✅ Step 5 |
| **Answer check** | Gemini compares each answer with the expected answer | ✅ Step 6 |
| Bigger embedding or re-ranking model | May understand more, but is slower | ⏳ Later, if the scores stop improving |
| Parent-child chunks | Search small chunks, send the bigger section | ⏳ Later, if answers miss nearby details |
| Splitting by meaning (semantic chunking) | Guesses where a topic ends | ❌ Your documents already have clear headings |
| Training your own model | Needs lots of data | ❌ Not needed |

### How a question travels through v3

```
question + chat history
      ↓
1. PLAN       Gemini writes 1 to 3 short searches
      ↓
2. SEARCH     by meaning (50 chunks) + by words (50 chunks)
      ↓
3. JOIN       the best 20 of both lists
      ↓
4. RE-RANK    a small model sorts the 20 again → best 6
      ↓
5. CUT OFF    weak chunks are dropped
      ↓
6. ANSWER     Gemini answers with [Source N]
```

### The files you will make

| Step | File | Folder |
|---|---|---|
| 1 | Excel cells → `excel_sheets.jsonl` ([Excel guide](../Step_1/EXCEL_INGESTION_V3_GUIDE.md)) | `Step_1` |
| 1 | New chunking cells → `chunks_v3.jsonl` ([Chunking guide](../Step_2_Chunking/CHUNKING_V3_GUIDE.md)) | `Step_2_Chunking` |
| 2 | `build_database_v3.py` | `Step_7_Improve_and_Evaluate` |
| 3 | `retriever_v3.py` | `Step_7_Improve_and_Evaluate` |
| 4 | `evaluate_search_v3.py` | `Step_7_Improve_and_Evaluate` |
| 5 | `chatbot_v3.py` | `Step_7_Improve_and_Evaluate` |
| 6 | `evaluate_answers_v3.py` | `Step_7_Improve_and_Evaluate` |
| 7 | Small changes in the Streamlit app | `Step_8_Streamlit_App` |

### Install

From the `Tech_Nova_Solutions` folder:

```bash
ragenv\Scripts\python.exe -m pip install rank-bm25 openpyxl
```

- `rank-bm25` = search by words
- `openpyxl` = read Excel files

---

## Step 1: Better chunks

This step has its own two guides. Do them in order:

| # | Guide | What it does | Output |
|---|---|---|---|
| 1 | [`Step_1/EXCEL_INGESTION_V3_GUIDE.md`](../Step_1/EXCEL_INGESTION_V3_GUIDE.md) | Reads the Excel **rule** sheets only (no personal data) | `Step_1/output/excel_sheets.jsonl` (8 sheets) |
| 2 | [`Step_2_Chunking/CHUNKING_V3_GUIDE.md`](../Step_2_Chunking/CHUNKING_V3_GUIDE.md) | 80-word chunks, removes repeated text and cover pages, adds the Excel chunks | `Step_2_Chunking/output/chunks_v3.jsonl` (1,965 chunks) |

When you're done, you should have:

```
Saved: 1965 chunks
Unique IDs? True
```

---

## Step 2: Build the new database

> ✅ **Did the step guides [Step 3 (v3)](../Step_3_Embeddings/EMBEDDINGS_V3_GUIDE.md) and [Step 4 (v3)](../Step_4_Vector_Database/VECTOR_DATABASE_V3_GUIDE.md)?** Then `technova_v3` already exists. Skip this step. The script below does the same thing in one go.

New chunks need new vectors. We save them in a **new** collection, `technova_v3`.

Save as `rag_chatbot/Step_7_Improve_and_Evaluate/build_database_v3.py`:

```python
"""
BUILD DATABASE V3
Reads chunks_v3.jsonl, turns every chunk into a vector, and saves them in the collection technova_v3.
Your old collections (technova_policies and technova_v2) are not touched.
"""
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

RAG_FOLDER = Path(__file__).parent.parent                     # rag_chatbot
CHUNKS_FILE = RAG_FOLDER / "Step_2_Chunking" / "output" / "chunks_v3.jsonl"
DB_FOLDER = RAG_FOLDER / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_v3"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# 1. Load the chunks
with open(CHUNKS_FILE, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
texts = [chunk["text"] for chunk in chunks]
print("Chunks loaded:", len(chunks))

# 2. Text -> vectors
embedder = SentenceTransformer(EMBEDDING_MODEL)
vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

# 3. Start with an empty technova_v3 (so you can run this file again)
client = chromadb.PersistentClient(path=str(DB_FOLDER))
if COLLECTION_NAME in [c.name for c in client.list_collections()]:
    client.delete_collection(COLLECTION_NAME)
collection = client.create_collection(COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})

# 4. Save in groups of 500
for start in range(0, len(chunks), 500):
    group = chunks[start:start + 500]
    collection.add(
        ids=[chunk["chunk_id"] for chunk in group],
        documents=[chunk["text"] for chunk in group],
        metadatas=[chunk["metadata"] for chunk in group],
        embeddings=vectors[start:start + 500].tolist(),
    )

print("Saved in", COLLECTION_NAME + ":", collection.count())
```

Run it (it takes a few minutes):

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe build_database_v3.py
```

You should see:

```
Chunks loaded: 1965
Saved in technova_v3: 1965
```

Stay in this folder for Steps 3 to 6.

---

## Step 3: The new retriever

This step has its own guide: [`Step_5_Retriever/RETRIEVER_V3_GUIDE.md`](../Step_5_Retriever/RETRIEVER_V3_GUIDE.md). It builds the 5 parts one by one (meaning search, word search, join, re-rank, cut-off), with real outputs, and ends with the complete file.

Save that file as `rag_chatbot/Step_7_Improve_and_Evaluate/retriever_v3.py`, because the next steps import it from this folder. Then run it:

```bash
..\..\ragenv\Scripts\python.exe retriever_v3.py
```

You should see:

```
Does a sabbatical count towards gratuity service?
    5.317  Leave_Policy.pdf, 10. Leave and Its Effect on Pay, Benefits and Service, page 16
   -2.971  PF_and_Gratuity_Guidelines.pdf, 5.3 Probation Employee, page 8

When do I get my relieving and experience letters?
    0.271  Resignation_Policy.pdf, 7.1 Exit steps, page 6
...
```

---

## Step 4: Evaluate the search

This runs the test questions through each version, so you see **what every change adds**. It doesn't use Gemini, so it's free.

> 📝 It uses the test file named in `Step_8_Streamlit_App/evaluation.py` (`TEST_FILE`). The numbers in this guide were measured on `RAG_Test_Questions_All_Documents.jsonl`. The project now uses the new `RAG_Eval_Set_v3.jsonl`, so your numbers will be different. Questions with `"answerable": false` are skipped here, because search has nothing to find for them.

Save as `rag_chatbot/Step_7_Improve_and_Evaluate/evaluate_search_v3.py`:

```python
"""
EVALUATE THE SEARCH (no Gemini, free)
Runs the 100 test questions through each version of the search and prints one line per version.
"""
import sys
from pathlib import Path

RAG_FOLDER = Path(__file__).parent.parent
sys.path.append(str(RAG_FOLDER / "Step_8_Streamlit_App"))

import evaluation as ev                                        # noqa: E402  has_evidence, load_tests
import rag_engine_v2 as v2                                     # noqa: E402  the v2 search
import retriever_v3 as v3                                      # noqa: E402

v2_collection = v3.chromadb.PersistentClient(path=str(v3.DB_FOLDER)).get_collection("technova_v2")


def to_chunks(ids):
    return [v3.CHUNKS[chunk_id] for chunk_id in ids[:v3.TOP_K]]


def v2_search(question):
    return v2.retrieve(question, v3.embedder, v2_collection, top_k=6)


def meaning_only(question):
    return to_chunks(v3.search_by_meaning(question))


def hybrid(question):
    return to_chunks(v3.join_lists(v3.search_by_meaning(question), v3.search_by_words(question)))


def hybrid_rerank(question):
    ids = v3.join_lists(v3.search_by_meaning(question), v3.search_by_words(question))
    return v3.rerank(question, ids[:v3.RERANK_K])[:v3.TOP_K]


VERSIONS = {
    "v2 (today)": v2_search,
    "v3 chunks, meaning only": meaning_only,
    "+ hybrid": hybrid,
    "+ re-ranking": hybrid_rerank,
    "+ cut-off (= final v3)": v3.retrieve,
}


def measure(search, tests):
    hits = points = useful = words = 0
    missed = []
    for test in tests:
        chunks = search(test["question"])
        result = ev.search_checks(test, chunks)
        hits += result["hit"]
        if result["rank"]:
            points += 1 / result["rank"]
        if not result["hit"]:
            missed.append(test["id"])
        with_fact = [c for c in chunks if any(ev.has_evidence(c, e) for e in test["evidence"])]
        useful += len(with_fact) / max(1, len(chunks))
        words += sum(len(c["text"].split()) for c in chunks)
    n = len(tests)
    return 100 * hits / n, points / n, 100 * useful / n, words / n, missed


if __name__ == "__main__":
    tests = [t for t in ev.load_tests() if t.get("answerable", True)]   # skip "should refuse" questions
    print(f"Test file: {ev.TEST_FILE.name} ({len(tests)} questions with an answer)\n")
    print(f"{'Version':<26}{'Hit rate':>9}{'MRR':>8}{'Useful':>9}{'Words':>7}")
    for name, search in VERSIONS.items():
        hit, mrr, useful, words, missed = measure(search, tests)
        print(f"{name:<26}{hit:>8.0f}%{mrr:>8.3f}{useful:>8.0f}%{words:>7.0f}")
    print("\nStill missed by the final version:", ", ".join(missed))
```

```bash
..\..\ragenv\Scripts\python.exe evaluate_search_v3.py
```

You should see (it takes about 2 minutes):

```
Version                    Hit rate     MRR   Useful  Words
v2 (today)                      68%   0.625      15%    536
v3 chunks, meaning only         73%   0.709      18%    412
+ hybrid                        77%   0.720      19%    428
+ re-ranking                    80%   0.784      20%    431
+ cut-off (= final v3)          80%   0.782      27%    373

Still missed by the final version: LV-03, LV-06, PY-01, AT-04, IT-01, RS-06, WF-02, WF-06, BN-02, SH-02, MR-01, NP-03, NP-05, XD-01, XD-02, XD-03, XD-05, XD-06, XD-09, XD-10
```

### How to read it

| Column | Meaning | Better is |
|---|---|---|
| **Hit rate** | Questions where **all** needed facts were found | Higher |
| **MRR** | How near the top the first useful chunk is (1 = always first) | Higher |
| **Useful** | Chunks that contain a needed fact. The rest is mostly noise | Higher |
| **Words** | Words sent to Gemini per question | Lower |

- **Smaller chunks and re-ranking** helped the most.
- **The cut-off** removed noise without losing a single hit.
- **7 of the 20 misses start with `XD`.** These questions need two documents, so one search isn't enough. Step 5 fixes that.

---

## Step 5: Tricky questions (plan the searches)

This step has its own guide: [`Step_6_Generation/GENERATION_V3_GUIDE.md`](../Step_6_Generation/GENERATION_V3_GUIDE.md). It explains why we plan the searches (with real examples), builds `plan_searches`, `retrieve_all` and `ask` one by one, and ends with the complete file.

Save that file as `rag_chatbot/Step_7_Improve_and_Evaluate/chatbot_v3.py`, next to `retriever_v3.py`. Then run it:

```bash
..\..\ragenv\Scripts\python.exe chatbot_v3.py
```

Try these, one after the other:

```
I want to visit Elephanta Caves for 5 days. What kind of leave should I apply for?
How many days of casual leave do I get?
and for interns?
Can I bring my pet dog to the office?
```

Look at the `Searches:` line first. If the searches are bad, the answer will be bad too.

> **Cost:** every question now needs 2 Gemini calls instead of 1.

---

## Step 6: Evaluate the answers

A good search doesn't guarantee a good answer. Here Gemini gets the expected answer and the bot's answer, and gives one verdict:

| Verdict | Meaning |
|---|---|
| **correct** | All important facts agree |
| **partly** | Right, but something is missing |
| **wrong** | A fact is different. **The most dangerous one** |
| **refused** | "I could not find this" |

Save as `rag_chatbot/Step_7_Improve_and_Evaluate/evaluate_answers_v3.py`:

```python
"""
EVALUATE THE ANSWERS (uses Gemini: 3 calls per question)
Gemini compares the chatbot's answer with the expected answer: correct, partly or wrong.
You can stop it and run it again: it continues where it stopped.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from google.genai import types

import chatbot_v3 as bot

THIS_FOLDER = Path(__file__).parent
sys.path.append(str(THIS_FOLDER.parent / "Step_8_Streamlit_App"))
import evaluation as ev                                        # noqa: E402

RESULTS_FILE = THIS_FOLDER / "answer_results_v3.json"
HOW_MANY = 20              # start with 20, then use 100
PAUSE = 15                 # seconds between questions (free Gemini keys have a limit per minute)

JUDGE_PROMPT = """You check the answers of an HR chatbot. Compare the BOT ANSWER with the EXPECTED ANSWER.
correct = it answers the question, and all important facts (numbers, dates, names) agree with the expected answer
partly  = the facts it gives are right, but something the question asked for is missing
wrong   = a fact disagrees with the expected answer
refused = the bot says it could not find the answer
Extra correct details are fine. Ignore style and source numbers.
Return only JSON: {"verdict": "...", "reason": "one short sentence"}"""


def judge(test, answer):
    response = bot.gemini.models.generate_content(
        model=bot.LLM_MODEL,
        contents=f"QUESTION: {test['question']}\n\nEXPECTED ANSWER: {test['expected_answer']}\n\nBOT ANSWER: {answer}",
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_PROMPT, response_mime_type="application/json", temperature=0),
    )
    return json.loads(response.text)


def check_one(test):
    result = bot.ask(test["question"])
    verdict = judge(test, result["answer"])
    return {
        "id": test["id"],
        "category": test["category"],
        "question": test["question"],
        "expected": test["expected_answer"],
        "answer": result["answer"],
        "searches": result["searches"],
        "facts_found": ev.search_checks(test, result["chunks"])["hit"],
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
    }


if __name__ == "__main__":
    tests = ev.load_tests()
    step = max(1, len(tests) // HOW_MANY)
    tests = tests[::step][:HOW_MANY]                           # spread over all topics

    rows = []
    if RESULTS_FILE.exists():
        rows = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    done = {row["id"] for row in rows}

    for test in tests:
        if test["id"] in done:
            continue
        row = ev.with_retry(check_one, test)                   # waits a minute if Gemini is busy
        rows.append(row)
        RESULTS_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{row['id']}  {row['verdict']:<8} {row['reason']}")
        time.sleep(PAUSE)

    print("\nQuestions:", len(rows))
    for verdict, count in Counter(row["verdict"] for row in rows).most_common():
        print(f"  {verdict:<8} {count:>3}  ({100 * count / len(rows):.0f}%)")
```

```bash
..\..\ragenv\Scripts\python.exe evaluate_answers_v3.py
```

It starts with 20 questions. When that works, set `HOW_MANY = 100` and run it again. It skips the questions that are already done.

> **Changed a prompt or a setting?** Rename `answer_results_v3.json` first (for example to `answer_results_v3_old.json`). Otherwise the old answers are kept, and you don't measure your change.

### Find out what to fix

Open `answer_results_v3.json` and look at every answer that is not `correct`:

| `facts_found` | Verdict | The problem is | Fix |
|---|---|---|---|
| `false` | refused / wrong / partly | **Search** | Look at `searches`, then the retriever |
| `true` | refused / wrong / partly | **Gemini's answer** | Improve `ANSWER_PROMPT`, or try a stronger model |

⚠️ **The judge is also an AI and makes mistakes.** Read all the `wrong` ones and about 10 `correct` ones yourself.

---

## Step 7: Use v3 in the Streamlit app

✅ **Done in the project.** The Step 8 files now use v3:

| File | What changed |
|---|---|
| `rag_engine.py` | Now a small file that calls `chatbot_v3.ask(question, history)` |
| `rag_engine_v2.py` | **New:** the old v2 chatbot, kept to compare (`evaluate_search_v3.py` uses it) |
| `app.py` | Chat history for follow-ups, "Searched for" under each answer, re-ranker "Score", the v3 settings in the sidebar |
| `evaluation.py` | Saves to `eval_results_v3.json`, optional correctness check (the judge from Step 6), compares with v2 on the same questions |

Everything is explained in the app guide: [`Step_8_Streamlit_App/STREAMLIT_APP_GUIDE.md`](../Step_8_Streamlit_App/STREAMLIT_APP_GUIDE.md).

### Restart the app

Stop it with `Ctrl+C` and start it again:

```bash
ragenv\Scripts\streamlit.exe run rag_chatbot\Step_8_Streamlit_App\app.py
```

The sidebar should show **Chunks in database: 1965 (`technova_v3`)**.

---

## Step 8: From v3 to production

Do these in order. The first three matter most before real employees use it.

| # | What | Why |
|---|---|---|
| 1 | **A fair final test:** write 20 to 30 **new** questions, and don't use them for tuning | The v3 settings were chosen with the older test file. 26 of its questions are also in the new file, so the real scores may be a bit lower |
| 2 | **Login and access rules** | Salary ranges or manager-only rules may not be for everyone |
| 3 | **Privacy check** with IT and legal | Questions go to Google. Check that your Gemini plan is allowed for employee data |
| 4 | **Logs:** question, searches, chunks, answer, time | Without logs you can't find out why an answer was wrong |
| 5 | **👍 / 👎 buttons** | Every 👎 becomes a new test question |
| 6 | **Automatic updates** when a policy changes | An old policy gives a wrong answer |
| 7 | **Test before every release:** run Steps 4 and 6, and don't release if the score drops | Stops new mistakes from reaching users |
| 8 | **Contact HR** button for refused questions | The user still gets help |

A possible release rule (agree on the numbers with HR): hit rate at least 80%, correct answers at least 90%, and **no wrong answers** about pay, leave or notice periods.

---

## Checklist

- [ ] `chunks_v3.jsonl` has 1965 chunks, and all IDs are unique
- [ ] No personal data sheets in `RULE_SHEETS`
- [ ] `technova_v3` has 1965 chunks
- [ ] `evaluate_search_v3.py` shows about 80% for the final version
- [ ] "and for interns?" works as a follow-up in `chatbot_v3.py`
- [ ] You read all the `wrong` answers in `answer_results_v3.json`
- [ ] The Streamlit app shows 1965 chunks

## What v3 does NOT handle yet

- **Old vs new questions:** some misses (for example PY-01 and IT-01) need a row from the "Version Comparison" table. Some of them can still be answered from another chunk.
- **Calculations:** Gemini does the maths itself and can make mistakes. For money and dates, calculate with Python code.
- **Personal questions** ("How much leave do I have left?"): that needs a connection to NovaHR, not documents.
- **Questions with no answer:** the retriever always sends at least one chunk. Gemini must refuse by itself (rule 2).

## Quick glossary

| Word | Meaning |
|---|---|
| **BM25** | Search by words. Rare words give more points |
| **Hybrid search** | Search by meaning + search by words |
| **RRF** | Joins two lists by place, not by score |
| **Re-ranker (cross-encoder)** | A small model that reads the question and the chunk together |
| **Cut-off** | Chunks below this score are dropped |
| **Query rewriting** | Turns the user's question into better searches |
| **LLM judge** | An LLM that checks the answers of another LLM |
| **Noise** | Text sent to the LLM that doesn't help with the answer |
