# Step 5 (v3): The Hybrid Retriever, Step by Step

In Step 4 (v3) you made the collection `technova_v3` (1,965 chunks).

In this step we build the **v3 retriever**. It finds chunks in **two ways** (meaning **and** words), joins the results, lets a small model **re-check** them, and throws away the weak ones.

> For v2, see [RETRIEVER_V2_GUIDE.md](RETRIEVER_V2_GUIDE.md).

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DATABASE ──► ⏭️ 5. RETRIEVER
                                                              (technova_v3)           (retriever_v3.py)
```

**v2 retriever:** meaning search → hide old rules → keep scores above 0.60 → top 6.

**v3 retriever (5 parts):**

```
question
   │
   ├──► 1. MEANING search (vectors) ──► 50 chunks ─┐
   │                                               ├──► 3. JOIN (RRF) ──► best 20
   └──► 2. WORD search (BM25)       ──► 50 chunks ─┘
                                                           │
                                                           ▼
                                   4. RE-RANK (reads question + chunk together) ──► best 6
                                                           │
                                                           ▼
                                   5. CUT OFF weak chunks ──► 1 to 6 chunks go to Gemini
```

**What you get** (100 test questions, `RAG_Test_Questions_All_Documents.jsonl`):

| | Hit rate | MRR | Words sent to Gemini |
|---|---|---|---|
| v2 | 68% | 0.625 | 536 |
| **v3** | **80%** | **0.782** | **373** |

---

## 1. Install

From the `Tech_Nova_Solutions` folder:

```bash
ragenv\Scripts\python.exe -m pip install rank-bm25
```

`rank-bm25` = search by words.

The re-ranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`, about 90 MB) comes with `sentence-transformers`, which you already have. It's already on your PC.

---

## 2. Build it step by step

Open `rag_chatbot/Step_5_Retriever/step5retriver.ipynb` and add these cells at the end.

We use one question as the running example, because v2 couldn't answer it:

> **"When do I get my relieving and experience letters?"**
> The answer is in a table row in `Resignation_Policy.pdf`: `Action: Relieving and experience letters; Who: HR; When / SLA: On LWD if cleared`

### Step 2.1: Open the model and the collection

```python
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DB_FOLDER = Path("../Step_4_Vector_Database/chroma_db")
COLLECTION_NAME = "technova_v3"

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")       # the SAME model as Step 3
collection = chromadb.PersistentClient(path=str(DB_FOLDER)).get_collection(COLLECTION_NAME)
print("Chunks in collection:", collection.count())
```

You should see: `Chunks in collection: 1965`.

### Step 2.2: Load all the chunks into memory

The word search (Part 2) needs **all** the chunk texts. So we read everything once:

```python
everything = collection.get()          # no question: just give me all records

ALL_IDS = everything["ids"]
CHUNKS = {}                            # chunk_id -> the chunk (text + labels)
for chunk_id, text, meta in zip(ALL_IDS, everything["documents"], everything["metadatas"]):
    CHUNKS[chunk_id] = {"chunk_id": chunk_id, "text": text, **meta}

print("Chunks loaded:", len(CHUNKS))
```

You should see: `Chunks loaded: 1965`.

- **`{**meta}`** copies all the labels (`source`, `section`, `version`, ...) into the chunk, so later we can write `chunk["source"]`.
- 1,965 short texts are small. They fit in memory easily.

### Step 2.3: Is the user asking about the old rules?

The same as v2:

```python
OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]


def asks_about_old_rules(question):
    question = question.lower()
    return any(word in question for word in OLD_RULE_WORDS)


print(asks_about_old_rules("How many casual leaves do I get?"))
print(asks_about_old_rules("What was the notice period in 2025?"))
```

You should see `False`, then `True`.

### Step 2.4: Part 1, search by MEANING

The same as the v2 search, with 2 changes: the **question prefix** (Step 3 v3 guide), and **50** results instead of 6, because the later parts will choose the best ones.

```python
SEARCH_K = 50              # chunks from each search
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


def search_by_meaning(question):
    where = None if asks_about_old_rules(question) else {"version": {"$ne": "archived"}}
    vector = embedder.encode(QUESTION_PREFIX + question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[vector], n_results=SEARCH_K, where=where)
    return results["ids"][0]                   # chunk ids, best first


question = "When do I get my relieving and experience letters?"
meaning_ids = search_by_meaning(question)
for chunk_id in meaning_ids[:3]:
    print(chunk_id)
```

You should see:

```
Employee_Handbook.pdf_s12_c0
Employee_Handbook.pdf_s103_c0
Employee_Handbook.pdf_s12_c2
```

❌ The top 3 are from the Employee Handbook. The right chunk (`Resignation_Policy.pdf`, Exit steps) is only at **place 6**.

**Why?** Meaning search understands the *topic* ("leaving the company, documents"), but doesn't care about the **exact words** "relieving" and "experience letters".

### Step 2.5: Part 2, search by WORDS (BM25)

BM25 is a classic word search, like the search in Windows Explorer but smarter:
- It counts how often the question's words appear in each chunk.
- **Rare** words ("relieving") get **more** points than common words ("leave", which is everywhere).

**a) Turn a text into simple words:**

```python
import re

# Very common words that don't help the word search
STOP_WORDS = set("""a an the is are was were be do does did i my me we you your of to in on for and or if it
what which who how when where can will with at by from this that have has had am not no as many much get
there their they after before""".split())


def get_words(text):
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue                                       # skip "the", "my", "when", ...
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]                               # "letters" -> "letter"
        words.append(word)
    return words


print(get_words("When do I get my relieving and experience letters?"))
print(get_words("How many Leaves do I get?"))
```

You should see:

```
['relieving', 'experience', 'letter']
['leave']
```

- `re.findall(r"[a-z0-9]+", ...)` = all runs of letters and numbers, so punctuation is gone.
- Removing the **plural s** lets "leaves" match "leave". Words of 4 letters or less (`days`, `has`) and words ending in `ss` (`process`) keep their s.

**b) Build the word index once:**

```python
from rank_bm25 import BM25Okapi

bm25 = BM25Okapi([get_words(text) for text in everything["documents"]])
print("Word index ready")
```

It takes less than a second.

**c) Search by words:**

```python
def search_by_words(question):
    scores = bm25.get_scores(get_words(question))          # one score per chunk
    show_old = asks_about_old_rules(question)

    found = []
    for chunk_id, score in zip(ALL_IDS, scores):
        if score <= 0:
            continue                                       # no word in common
        if CHUNKS[chunk_id]["version"] == "archived" and not show_old:
            continue                                       # hide the old 2025 rules
        found.append((score, chunk_id))

    found.sort(reverse=True)                               # highest score first
    return [chunk_id for score, chunk_id in found[:SEARCH_K]]


word_ids = search_by_words(question)
for chunk_id in word_ids[:3]:
    print(chunk_id)
```

You should see:

```
Resignation_Policy.pdf_s14_c2
Resignation_Policy.pdf_s64_c1
Work_From_Home_Policy.docx_s30_c0
```

✅ The right chunk (`Resignation_Policy.pdf_s14_c2`, Exit steps) is at **place 1**.

- `found.sort(reverse=True)` sorts the `(score, chunk_id)` pairs by the **first** item, the score.
- We hide old rules here too, like in the meaning search.

| | Good at | Bad at |
|---|---|---|
| **Meaning** | Different words, same idea ("encash" ≈ "paid out") | Exact names and codes: `G3`, `P1`, `Makar Sankranti` |
| **Words** | Exact names and codes | Different words for the same idea |

They are good at **opposite** things, so we use **both**.

### Step 2.6: Part 3, JOIN the two lists (RRF)

We can't add the scores: meaning gives `0.75`, BM25 gives `14.2`. They're different scales. So we use the **place** in each list instead:

```
points = 1 / (60 + place)
```

| Place | Points |
|---|---|
| 1 | 1/61 = 0.0164 |
| 2 | 1/62 = 0.0161 |
| 10 | 1/70 = 0.0143 |
| 50 | 1/110 = 0.0091 |

A chunk in **both** lists gets points **twice**, so it rises to the top. This is called **Reciprocal Rank Fusion (RRF)**.

```python
def join_lists(*lists):
    points = {}
    for ids in lists:
        for place, chunk_id in enumerate(ids, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
    return sorted(points, key=points.get, reverse=True)       # most points first


print(join_lists(["A", "B", "C"], ["C", "D", "A"]))
```

You should see: `['A', 'C', 'B', 'D']`

- **A**: place 1 + place 3 → the most points.
- **C**: place 3 + place 1 → almost the same as A.
- **B** and **D** are in one list only.

Now the real question:

```python
joined = join_lists(meaning_ids, word_ids)
print("Chunks after joining:", len(joined))
print("First:", joined[0])
```

You should see:

```
Chunks after joining: 89
First: Resignation_Policy.pdf_s14_c2
```

✅ The right chunk is first. 89, not 100, because 11 chunks were in both lists.

- **`*lists`** = the function accepts **any number** of lists. We'll use this in Step 6 (v3), when one question becomes several searches.
- **`points.get(chunk_id, 0)`** = the points so far, or 0 the first time.
- **Why 60?** It's the standard number from the paper that invented RRF. It stops place 1 from being much stronger than place 2.

### Step 2.7: Part 4, RE-RANK

The searches compare **two vectors made separately**: the question's and the chunk's. The **re-ranker** is different: it reads the question and the chunk **together**, like a person would, and gives a score.

It's more accurate but slower, so it only reads the **best 20** from Part 3.

```python
from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"     # a fixed model version (the one already on your PC)

reranker = CrossEncoder(RERANK_MODEL, max_length=512, revision=RERANK_REVISION)

print(reranker.predict([
    ("Can I encash my sick leave?", "Leave type: Sick Leave (SL); Encashable: No"),
    ("Can I encash my sick leave?", "Laptops must be returned on the last working day."),
]))
```

You should see:

```
[  5.1956825 -11.252885 ]
```

- **+5.2** = good match. **-11.3** = no match at all.
- The scores go from about **-11** to **+10**. They're **not** 0 to 1 like the similarity scores. A score below 0 can still be useful.
- `max_length=512` = read at most 512 tokens of question + chunk. Our chunks are at most 243.
- **`revision`** = use exactly this version of the model. On your network, downloading the newest version hangs, but this version is already on your PC and works the same.

Now re-rank the real question:

```python
RERANK_K = 20              # chunks the re-ranker reads


def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:                                  # PDF: add the page
        label += f", page {chunk['page']}"
    return label


def rerank(question, ids):
    pairs = [(question, CHUNKS[chunk_id]["text"]) for chunk_id in ids]
    scores = reranker.predict(pairs)                       # one score per pair

    found = []
    for chunk_id, score in zip(ids, scores):
        found.append({**CHUNKS[chunk_id], "score": round(float(score), 3)})
    found.sort(key=lambda chunk: chunk["score"], reverse=True)
    return found


for chunk in rerank(question, joined[:RERANK_K])[:6]:
    print(f"{chunk['score']:>8.3f}  {source_label(chunk)}")
```

You should see:

```
   0.271  Resignation_Policy.pdf, 7.1 Exit steps, page 6
  -4.976  Resignation_Policy.pdf, C2. Glossary, page 16
  -7.276  Bonus_Increment_Policy.docx, 28.1 Increments
  -7.400  Employee_Handbook.pdf, 23.1 Employment, page 29
 -10.162  Notice_Period_Policy.docx, 3. Notice Buyout
 -10.560  Employee_Handbook.pdf, 11. Your First 90 Days, page 17
```

✅ The right chunk is first, and the re-ranker shows clearly that the others are **much worse** (-5 to -10). That gap is what we use in Part 5.

- **`key=lambda chunk: chunk["score"]`** = sort the chunks by their score.

### Step 2.8: Part 5, CUT OFF the weak chunks

Why send Gemini 5 chunks that don't help? They are **noise**: more to read, more chance of mixing things up. So we drop every chunk below **-3**, but **always keep the best one**:

```python
TOP_K = 6                  # at most this many chunks go to Gemini
MIN_RERANK_SCORE = -3      # weaker chunks are dropped (the best one always stays)


def retrieve(question, top_k=TOP_K):
    ids = join_lists(search_by_meaning(question), search_by_words(question))   # Parts 1, 2, 3
    found = rerank(question, ids[:RERANK_K])[:top_k]                           # Part 4
    strong = [chunk for chunk in found if chunk["score"] >= MIN_RERANK_SCORE]  # Part 5
    return strong or found[:1]                                                 # always keep the best one


for chunk in retrieve(question):
    print(f"{chunk['score']:>8.3f}  {source_label(chunk)}")
```

You should see:

```
   0.271  Resignation_Policy.pdf, 7.1 Exit steps, page 6
```

✅ **One** chunk, and it's the right one. In v2, Gemini got 6 chunks and still said "I could not find this".

- **`strong or found[:1]`** = if `strong` is empty, use the best chunk instead. So Gemini always gets something to judge.
- **Why -3?** I tested it on the 100 questions: the hit rate stayed the same (80%), and the words sent to Gemini dropped from 431 to 373.

### Step 2.9: Try different kinds of questions

```python
def show(question):
    print("\nQ:", question)
    for chunk in retrieve(question):
        print(f"  {chunk['score']:>8.3f}  {chunk['version']:<9} {source_label(chunk)}")


show("Is Makar Sankranti a holiday in Pune?")
show("How many casual leave days did we get in 2025?")
show("What is the overtime rate for G1 employees?")
show("Who built the Elephanta Caves?")
```

**Real results:**

```
Q: Is Makar Sankranti a holiday in Pune?
     5.153  reference Holiday_and_Overtime_Policy.xlsx, Holiday Calendar
     4.910  reference Holiday_and_Overtime_Policy.xlsx, Holiday Calendar
     0.498  current   Leave_Policy.pdf, 19.8 Locations, page 32
    -0.912  current   Leave_Policy.pdf, 20.18 Transfer with different holidays, page 34
    -2.047  current   Leave_Policy.pdf, 12.2 Pune (Maharashtra), page 22

Q: How many casual leave days did we get in 2025?
     6.981  archived  Leave_Policy.pdf, B3.1 Casual Leave (CL), page 41
     6.841  current   Leave_Policy.pdf, 4.1 Casual Leave (CL), page 11
     6.269  reference Leave_Policy.pdf, C1. Version Comparison: 2025 (v3.0) and 2026 (v4.0), page 48
     ...

Q: What is the overtime rate for G1 employees?
     4.186  current   Bonus_Increment_Policy.docx, 29.12 Statutory bonus for a G1 employee
     1.642  current   Leave_Policy.pdf, 4.11 Compensatory Off, page 13
     1.519  reference Holiday_and_Overtime_Policy.xlsx, OT Rules
     ...

Q: Who built the Elephanta Caves?
   -11.083  current   Employee_Handbook.pdf, 2. Welcome to TechNova, page 9
```

What each one shows:

| Question | What happened |
|---|---|
| **Makar Sankranti** | ✅ Meaning search alone put the Excel row at place 4 (Step 3 v3 guide). **Word search** found the exact name, and the re-ranker put it **first**. |
| **2025** | ✅ "2025" turned the filter off, so the **old** rule is first, with the current rule and the comparison next to it. |
| **Overtime G1** | ⚠️ `OT Rules` is only **3rd**. The re-ranker liked "G1 employee" in the bonus chunk. It's still sent to Gemini (inside the 6), so Gemini can answer, but it's not perfect. |
| **Elephanta Caves** | ✅ Not a TechNova question. Only 1 chunk, with **-11**, which means "nothing matches". Gemini gets almost nothing and says "I could not find this". |

### Step 2.10: Prepare the chunks for Gemini

The same as v2:

```python
def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


print(build_context(retrieve(question)))
```

You should see:

```
[Source 1: Resignation_Policy.pdf, 7.1 Exit steps, page 6]
Resignation Policy | Current policy (version 4.0, effective 1 April 2026) | 7.1 Exit steps
Step: 7; Action: F&F settlement; Who: Finance; When / SLA: Within 30 days of LWD
Step: 8; Action: Relieving and experience letters; Who: HR; When / SLA: On LWD if cleared
```

That's exactly what Gemini needs: the answer, the source, and nothing else.

---

## 3. What each part adds (measured)

On the 100 questions of `RAG_Test_Questions_All_Documents.jsonl` (no Gemini, so it's free):

| Version | Hit rate | MRR | Useful chunks | Words to Gemini |
|---|---|---|---|---|
| v2 | 68% | 0.625 | 15% | 536 |
| v3 chunks, meaning only (Part 1) | 73% | 0.709 | 18% | 412 |
| + word search and join (Parts 2, 3) | 77% | 0.720 | 19% | 428 |
| + re-ranking (Part 4) | 80% | 0.784 | 20% | 431 |
| **+ cut-off (Part 5) = final v3** | **80%** | **0.782** | **27%** | **373** |

- **Every part helps.** The cut-off doesn't find more facts, but it removes **noise**: fewer words, and more of them useful.
- To measure it yourself, see `evaluate_search_v3.py` in the v3 guide, Step 4.

**Speed:** about **1 second** per question on a laptop. Most of it is the re-ranker.

---

## 4. The complete file: `retriever_v3.py`

Save it as **`rag_chatbot/Step_7_Improve_and_Evaluate/retriever_v3.py`**. The later v3 files (`chatbot_v3.py`, the evaluation, the app) import it from that folder.

```python
"""
RETRIEVER V3
1. Search by meaning  (vectors)   -> 50 chunks
2. Search by words    (BM25)      -> 50 chunks
3. Join both lists    (RRF)       -> best 20
4. Re-rank            (a small model reads question + chunk) -> best 6
5. Cut off the weak chunks        -> 1 to 6 chunks go to the LLM
"""
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DB_FOLDER = Path(__file__).parent.parent / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_v3"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"                     # same model as Step 3
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"   # a fixed model version

SEARCH_K = 50              # chunks from each search
RERANK_K = 20              # chunks the re-ranker reads
TOP_K = 6                  # at most this many chunks go to the LLM
MIN_RERANK_SCORE = -3      # weaker chunks are dropped (the best one always stays)

# bge models work a little better when the QUESTION starts with this sentence
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "

OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]

# Very common words that don't help the word search
STOP_WORDS = set("""a an the is are was were be do does did i my me we you your of to in on for and or if it
what which who how when where can will with at by from this that have has had am not no as many much get
there their they after before""".split())


# ---------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------
def get_words(text):
    """'How many Leaves?' -> ['leave']   (small letters, no common words, no plural s)"""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


embedder = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANK_MODEL, max_length=512, revision=RERANK_REVISION)
collection = chromadb.PersistentClient(path=str(DB_FOLDER)).get_collection(COLLECTION_NAME)

everything = collection.get()
ALL_IDS = everything["ids"]
CHUNKS = {}                                                    # chunk_id -> the chunk
for chunk_id, text, meta in zip(ALL_IDS, everything["documents"], everything["metadatas"]):
    CHUNKS[chunk_id] = {"chunk_id": chunk_id, "text": text, **meta}

bm25 = BM25Okapi([get_words(text) for text in everything["documents"]])


# ---------------------------------------------------------------
# 1. Search by meaning
# ---------------------------------------------------------------
def asks_about_old_rules(question):
    question = question.lower()
    return any(word in question for word in OLD_RULE_WORDS)


def search_by_meaning(question):
    where = None if asks_about_old_rules(question) else {"version": {"$ne": "archived"}}
    vector = embedder.encode(QUESTION_PREFIX + question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[vector], n_results=SEARCH_K, where=where)
    return results["ids"][0]                                   # chunk ids, best first


# ---------------------------------------------------------------
# 2. Search by words
# ---------------------------------------------------------------
def search_by_words(question):
    scores = bm25.get_scores(get_words(question))
    show_old = asks_about_old_rules(question)

    found = []
    for chunk_id, score in zip(ALL_IDS, scores):
        if score <= 0:
            continue                                           # no word in common
        if CHUNKS[chunk_id]["version"] == "archived" and not show_old:
            continue                                           # hide the old 2025 rules
        found.append((score, chunk_id))

    found.sort(reverse=True)
    return [chunk_id for score, chunk_id in found[:SEARCH_K]]


# ---------------------------------------------------------------
# 3. Join the two lists (Reciprocal Rank Fusion)
# ---------------------------------------------------------------
def join_lists(*lists):
    points = {}
    for ids in lists:
        for place, chunk_id in enumerate(ids, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
    return sorted(points, key=points.get, reverse=True)


# ---------------------------------------------------------------
# 4. Re-rank
# ---------------------------------------------------------------
def rerank(question, ids):
    pairs = [(question, CHUNKS[chunk_id]["text"]) for chunk_id in ids]
    scores = reranker.predict(pairs)

    found = []
    for chunk_id, score in zip(ids, scores):
        found.append({**CHUNKS[chunk_id], "score": round(float(score), 3)})
    found.sort(key=lambda chunk: chunk["score"], reverse=True)
    return found


# ---------------------------------------------------------------
# 5. Everything together, with the cut-off
# ---------------------------------------------------------------
def retrieve(question, top_k=TOP_K):
    ids = join_lists(search_by_meaning(question), search_by_words(question))
    found = rerank(question, ids[:RERANK_K])[:top_k]
    strong = [chunk for chunk in found if chunk["score"] >= MIN_RERANK_SCORE]
    return strong or found[:1]                                 # always keep the best one


def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:
        label += f", page {chunk['page']}"
    return label


def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    for question in ["Does a sabbatical count towards gratuity service?",
                     "When do I get my relieving and experience letters?",
                     "Is Makar Sankranti a holiday in Pune?"]:
        print("\n" + question)
        for chunk in retrieve(question):
            print(f"  {chunk['score']:>7.3f}  {source_label(chunk)}")
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe retriever_v3.py
```

You should see (loading the models takes about 30 seconds):

```
Does a sabbatical count towards gratuity service?
    5.317  Leave_Policy.pdf, 10. Leave and Its Effect on Pay, Benefits and Service, page 16
   -2.971  PF_and_Gratuity_Guidelines.pdf, 5.3 Probation Employee, page 8

When do I get my relieving and experience letters?
    0.271  Resignation_Policy.pdf, 7.1 Exit steps, page 6

Is Makar Sankranti a holiday in Pune?
    5.153  Holiday_and_Overtime_Policy.xlsx, Holiday Calendar
    4.910  Holiday_and_Overtime_Policy.xlsx, Holiday Calendar
    0.498  Leave_Policy.pdf, 19.8 Locations, page 32
   -0.912  Leave_Policy.pdf, 20.18 Transfer with different holidays, page 34
   -2.047  Leave_Policy.pdf, 12.2 Pune (Maharashtra), page 22
```

In your last v2 test, the bot answered "I could not find this" to the first two questions.

> ⚠️ **Hangs at "Loading" or downloading?** Check that `revision=RERANK_REVISION` is in the `CrossEncoder(...)` line. Without it, the model tries to download its newest version, which hangs on your network.

---

## 5. Checklist

- [ ] `rank-bm25` installed
- [ ] `Chunks loaded: 1965`
- [ ] Meaning search: right chunk at place 6. Word search: place 1.
- [ ] `join_lists(["A","B","C"], ["C","D","A"])` gives `['A', 'C', 'B', 'D']`
- [ ] The re-ranker gives about **+5.2** and **-11.3** for the test pair
- [ ] `retrieve(...)` for the relieving letters gives **1** chunk: `7.1 Exit steps`
- [ ] Elephanta Caves gives 1 chunk with about **-11**
- [ ] `retriever_v3.py` saved in `Step_7_Improve_and_Evaluate` and runs

---

## 6. What this version does NOT handle yet

| # | Problem | Example | Fix |
|---|---|---|---|
| 1 | **Questions that need 2 or more documents** | "I'm resigning with 20 days of EL. How is it paid, and when?" needs Leave **and** Resignation rules | Split the question into 2 or 3 searches: v3 guide, Step 5 |
| 2 | **Follow-up questions** | "and for interns?" has no topic on its own | Use the chat history: v3 guide, Step 5 |
| 3 | **The re-ranker can be fooled by one word** | "Overtime for G1": a G1 **bonus** chunk is first | A bigger re-ranker (slower), or more test questions to tune |
| 4 | **The word list for old rules is fixed** | "last year's policy" is not in `OLD_RULE_WORDS` | Add more words, or let Gemini decide (v3 guide, Step 5) |
| 5 | **Out-of-scope questions with matching words** | "What is TechNova's share price?" gets a positive score | The prompt tells Gemini to say "I could not find this" |

---

## 7. Next step: Step 6 (generation)

The retriever is ready. Next, **`chatbot_v3.py`**: it splits tricky questions into searches, uses `retrieve` for each, and asks Gemini to answer with sources.

It's in the v3 guide, **Step 5: Tricky questions**: [`Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md`](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md)

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Meaning search (dense)** | Compare vectors. Finds the same idea in different words. |
| **Word search (BM25)** | Count matching words; rare words count more. Finds exact names and codes. |
| **Hybrid search** | Meaning + word search together. |
| **Stop words** | Very common words ("the", "my") that we ignore in the word search. |
| **RRF (Reciprocal Rank Fusion)** | Join lists by **place**: `1 / (60 + place)` points per list. |
| **Re-ranker (cross-encoder)** | A small model that reads the question and a chunk **together** and scores the match. |
| **Re-rank score** | About -11 (no match) to +10 (great match). Not 0 to 1. |
| **Cut-off** | Drop chunks below a score (here -3), but always keep the best. |
| **`revision`** | A fixed version of a model, so it never changes without you knowing. |
