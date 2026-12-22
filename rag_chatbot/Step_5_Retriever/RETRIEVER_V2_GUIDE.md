# Step 5 (v2): The Smarter Retriever

In Step 4 you stored **1,460 smart chunks** in the collection `technova_v2`.

In this step we update the **retriever**: the code that takes a question and gives back the best chunks. The new one uses the labels you added (`version`, `section`) to **hide old 2025 rules** and **show better sources**.

> New to retrievers? Read sections 1 to 3 of [RETRIEVER_GUIDE.md](RETRIEVER_GUIDE.md) first. They explain the idea, `TOP_K` and `MIN_SCORE`. This guide doesn't repeat them.

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. SMART CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ⏭️ 5. RETRIEVER ──► 6. GENERATION
                                                                 (technova_v2)      (find the chunks)   (LLM writes the answer)
```

---

## 1. What is different this time?

| | Old retriever | New retriever (v2) |
|---|---|---|
| Collection | `technova_policies` (419 chunks) | `technova_v2` (1,460 chunks) |
| Old 2025 rules | Mixed with the current rules | **Hidden**, unless the user asks about them |
| Source shown | File + page | File + **section** + page (Word files have no page) |
| `TOP_K`, `MIN_SCORE` | 4 and 0.60 | **The same** |
| Right answer found (24 test questions) | 17 | **23** |

The new flow has **one new step** (①):

```
 question
    │
    ▼
 ① Is the user asking about the OLD rules?     ◄── NEW
       no  → search everything except archived chunks
       yes → search everything
    │
    ▼
 ② Turn the question into 384 numbers
    │
    ▼
 ③ Ask ChromaDB for the 4 closest chunks
    │
    ▼
 ④ Drop weak matches (score below 0.60)
    │
    ▼
 best chunks
```

Nothing new to install.

---

## 2. Build it step by step

Create a new notebook: `rag_chatbot/Step_5_Retriever/step5retriever_v2.ipynb`.

### Step 2.1: Open the model and the new collection

```python
import chromadb
from sentence_transformers import SentenceTransformer

DB_FOLDER = "../Step_4_Vector_Database/chroma_db"
COLLECTION_NAME = "technova_v2"                 # the NEW collection
MODEL_NAME = "BAAI/bge-small-en-v1.5"           # the SAME model as Step 3

model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=DB_FOLDER)
collection = client.get_collection(COLLECTION_NAME)

print("Chunks in database:", collection.count())
```

**You should see:** `Chunks in database: 1460`.

> Error "Collection does not exist"? Do Step 4 (v2) first.

### Step 2.2: Is the user asking about the old rules?

Most people want the **current** rule. But some ask *"What was the paternity leave in the old 2025 policy?"*, and then we must **not** hide the old chunks. This small function checks for that:

```python
OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]


def asks_about_old_rules(question):
    question = question.lower()                 # so "Old Policy" matches "old policy"
    for word in OLD_RULE_WORDS:
        if word in question:
            return True
    return False


print(asks_about_old_rules("How many weeks of maternity leave do I get?"))
print(asks_about_old_rules("What was the paternity leave in the old 2025 policy?"))
print(asks_about_old_rules("Can I transfer PF from my previous employer?"))
```

**You should see:**

```
False
True
False
```

> **Why `"old policy"` and not just `"old"`?** Python looks for the letters anywhere, so `"old"` is also found inside "h**old**" and "t**old**". And `"previous"` alone would match "my **previous** employer", which has nothing to do with old rules. The old PF rules would then come back into the results. Longer phrases are safer.

### Step 2.3: The new `retrieve` function

```python
TOP_K = 4            # how many chunks to bring back
MIN_SCORE = 0.60     # ignore chunks less similar than this


def retrieve(question, top_k=TOP_K, min_score=MIN_SCORE):
    # ① choose the filter
    if asks_about_old_rules(question):
        where = None                                  # search everything
    else:
        where = {"version": {"$ne": "archived"}}      # $ne = "not equal": hide the old rules

    # ② question -> 384 numbers
    question_vector = model.encode(question, normalize_embeddings=True).tolist()

    # ③ ask ChromaDB for the closest chunks
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=top_k,
        where=where,
    )

    # ④ keep only good matches, in a simple format
    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1 - distance                          # distance -> similarity (higher = better)
        if score < min_score:
            continue
        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta["source"],
            "category": meta["category"],
            "section": meta["section"],               # NEW
            "version": meta["version"],               # NEW
            "page": meta["page"],                     # 0 for Word files
            "text": text,
        })
    return found
```

Only 3 things changed from the old version: part **①**, `where=where`, and the two **NEW** lines.

> From here on, the numbers are **similarity** scores again: **higher = better**.

### Step 2.4: Show the source properly

Word files have no page number (`page` is `0`), so we show the page only when there is one:

```python
def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:
        label += f", page {chunk['page']}"
    return label


def show_results(question, found):
    print(f"\nQuestion: {question}")
    if not found:
        print("  No good match found.")
        return
    for i, chunk in enumerate(found, start=1):
        print(f"  {i}. {chunk['score']:.3f} | {chunk['version']} | {source_label(chunk)}")
```

### Step 2.5: Try 4 different questions

```python
questions = [
    "How many casual leave days do I get in a year?",               # current rule, PDF
    "What is the notice period for a G1 employee?",                 # Word file
    "What was the paternity leave in the old 2025 policy?",         # old rule
    "What is the capital of France?",                               # not in the documents
]

for question in questions:
    show_results(question, retrieve(question))
```

**Real results on your data:**

```
Question: How many casual leave days do I get in a year?
  1. 0.839 | current | Leave_Policy.pdf, 4.1 Casual Leave (CL), page 11
  2. 0.787 | current | Leave_Policy.pdf, 19.1 Entitlements, page 29
  3. 0.777 | current | Leave_Policy.pdf, 3.3 Half-day leave, page 10
  4. 0.761 | current | Leave_Policy.pdf, 3.5 Maximum continuous leave, page 10

Question: What is the notice period for a G1 employee?
  1. 0.805 | current | Notice_Period_Policy.docx, 13.1 Notice
  2. 0.801 | current | Notice_Period_Policy.docx, 7.4 Permanent Employee
  3. 0.774 | current | Notice_Period_Policy.docx, 2. Notice Period by Grade and Category
  4. 0.753 | current | Attendance_Policy.pdf, 22.6 Special situations, page 18

Question: What was the paternity leave in the old 2025 policy?
  1. 0.843 | current | Leave_Policy.pdf, 22.4 HRC/LV/2026/01: Paternity leave for births from 1 January 2026, page 37
  2. 0.771 | current | Leave_Policy.pdf, 4.8 Paternity Leave, page 12
  3. 0.757 | archived | Leave_Policy.pdf, Part B - Archived Version 3.0 (2025), page 38
  4. 0.757 | archived | Leave_Policy.pdf, B3.8 Paternity Leave, page 42

Question: What is the capital of France?
  No good match found.
```

What each one shows:

1. ✅ **Current rule:** no `archived` chunk. The old 7-day rule is hidden.
2. ✅ **Word file:** found, and the source shows the section because there is no page.
3. ✅ **Old rule:** the filter is off, so the old chunks appear. The current rule is there too, and that's fine: each chunk's header tells the LLM which version it is.
4. ✅ **Unrelated question:** nothing passes 0.60, so the chatbot can say "I don't know".

### Step 2.6: Prepare the chunks for the LLM

```python
def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


print(build_context(retrieve("What is the notice period for a G1 employee?"))[:420])
```

**You should see** the first source, then the start of the second:

```
[Source 1: Notice_Period_Policy.docx, 13.1 Notice]
Notice Period Policy | Current policy (version 4.0, effective 1 April 2026) | 13.1 Notice
Q. What is my notice period?
G1-G2 45 days, G3-G5 60, G6+ 90; probation 30.
...
```

This is the text Gemini will read in Step 6.

---

## 3. Measure it (don't just hope)

You already have a test set with **28 questions and their answers** in the Step 8 folder. For each question we check: is there a chunk from the **right file** that contains the **right answer**?

```python
import json
from collections import Counter

with open("../Step_8_Streamlit_App/test_set.json", encoding="utf-8") as f:
    tests = json.load(f)


def clean(text):
    return " ".join(text.lower().split())       # ignore capital letters and extra spaces


def has_answer(found, test):
    for chunk in found:
        right_file = chunk["source"] in test["sources"]
        right_text = clean(test["answer_contains"]) in clean(chunk["text"])
        if right_file and right_text:
            return True
    return False


total = Counter()
correct = Counter()
old_chunks = 0

for test in tests:
    if test["type"] == "unanswerable":          # these have no right answer to look for
        continue
    found = retrieve(test["question"])
    total[test["type"]] += 1
    if has_answer(found, test):
        correct[test["type"]] += 1
    else:
        print("❌", test["id"], test["question"])
    if test["type"] != "old_version":           # questions about the CURRENT rules
        old_chunks += sum(chunk["version"] == "archived" for chunk in found)

for question_type in total:
    print(f"{question_type:<12} {correct[question_type]} / {total[question_type]}")
print(f"{'ALL':<12} {sum(correct.values())} / {sum(total.values())}")
print("Old chunks shown for current-rule questions:", old_chunks)
```

**Real result:**

```
❌ q15 Which grade is a Vice President?
fact         9 / 9
table        5 / 6
docx         6 / 6
old_version  3 / 3
ALL          23 / 24
Old chunks shown for current-rule questions: 0
```

### Before and after (same 24 questions)

| Retriever | Right answer found | Old chunks shown |
|---|---|---|
| Old data (`technova_policies`) | 17 / 24 | 23 (counted by page number in the Step 7 guide) |
| New data, **no** filter | 23 / 24 | 25 |
| New data **with** filter (this guide) | **23 / 24** | **0** |

So each part does its own job:

- The **new chunks and Word files** find more answers (17 → 23).
- The **filter** removes the old rules (25 → 0).

### Should we change `TOP_K` or `MIN_SCORE`?

I tested both on these 28 questions, and **no change is needed** here:

- **`TOP_K`:** 3, 4, 5, 6 and 8 all find the same 23 answers. More chunks only give the LLM more text to read, so 4 is enough for this test. (On the bigger 100-question test, 6 finds more: 74 against 69. That's why the Streamlit app uses 6.)
- **`MIN_SCORE`:** the lowest top score of an answerable question is **0.657**. France (0.481) and chocolate cake (0.502) are below 0.60, so they are dropped. **Keep 0.60.**

> ⚠️ **Two unrelated questions still pass:** "Can I bring my pet dog to the office?" (0.620) and "What is the TechNova share price today?" (0.702). The retriever can't catch these. In Step 6, the LLM must read the chunks and say "I could not find this".

---

## 4. The complete file: `retriever_v2.py`

Save this as `rag_chatbot/Step_5_Retriever/retriever_v2.py`. **Step 6 will import it.**

> The Step 7 guide also has a `retriever_v2.py`. **Use this one instead.** It has the same function names, so the Step 7 scripts work with it, and its check for old-rule questions is safer (see Step 2.2). Skip the "change the two switches" part of Phase E, because it's already done here.

```python
"""
RETRIEVER V2
------------
Question in  ->  best matching chunks out.

1. Hide the archived (2025) rules, unless the question asks about them
2. Turn the question into 384 numbers (same model as the chunks!)
3. Ask ChromaDB for the closest chunks
4. Drop weak matches (score below MIN_SCORE)
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                 # the Step_5_Retriever folder
DB_FOLDER = THIS_FOLDER.parent / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_v2"
MODEL_NAME = "BAAI/bge-small-en-v1.5"               # MUST be the same model as Step 3

TOP_K = 4            # how many chunks to bring back
MIN_SCORE = 0.60     # ignore chunks less similar than this

OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]

# ---------------------------------------------------------------
# Load once, when this file is opened
# ---------------------------------------------------------------
print("Loading embedding model and database...")
model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = client.get_collection(COLLECTION_NAME)
print(f"Ready. {collection.count()} chunks in the database.")


# ---------------------------------------------------------------
# Step A: is the user asking about the old rules?
# ---------------------------------------------------------------
def asks_about_old_rules(question):
    question = question.lower()
    for word in OLD_RULE_WORDS:
        if word in question:
            return True
    return False


# ---------------------------------------------------------------
# Step B: find the best chunks for a question
# ---------------------------------------------------------------
def retrieve(question, top_k=TOP_K, min_score=MIN_SCORE):
    if asks_about_old_rules(question):
        where = None                                  # search everything
    else:
        where = {"version": {"$ne": "archived"}}      # hide the old rules

    question_vector = model.encode(question, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=top_k,
        where=where,
    )

    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1 - distance
        if score < min_score:
            continue
        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta["source"],
            "category": meta["category"],
            "section": meta["section"],
            "version": meta["version"],
            "page": meta["page"],
            "text": text,
        })
    return found


# ---------------------------------------------------------------
# Step C: show the results and prepare them for the LLM
# ---------------------------------------------------------------
def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:                             # Word files have no page number
        label += f", page {chunk['page']}"
    return label


def show_results(question, found):
    print(f"\nQuestion: {question}")
    if not found:
        print("  No good match found.")
        return
    for i, chunk in enumerate(found, start=1):
        print(f"  {i}. {chunk['score']:.3f} | {chunk['version']} | {source_label(chunk)}")


def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------
# Try it: type questions, press Enter on an empty line to stop
# ---------------------------------------------------------------
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or press Enter to quit): ").strip()
        if question == "":
            break
        show_results(question, retrieve(question))
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_5_Retriever
..\..\ragenv\Scripts\python.exe retriever_v2.py
```

---

## 5. Checklist

- [ ] `collection.count()` shows **1460**
- [ ] Step 2.2 prints **False, True, False**
- [ ] The casual leave question shows **no** `archived` chunk
- [ ] The "old 2025 policy" question **does** show `archived` chunks
- [ ] The France question gives **No good match found**
- [ ] The test gives **23 / 24** and **0** old chunks
- [ ] `retriever_v2.py` is saved and runs

---

## 6. What this version does NOT handle yet

| # | Issue | In simple words | Fix later |
|---|---|---|---|
| 1 | **Exact words** (q15) | "Vice President" → `G9` is in a table of the Employee Handbook, but search by meaning prefers chunks about promotions | **Hybrid search**: meaning + keywords (Phase G of the [Step 7 guide](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_GUIDE.md)) |
| 2 | **Old-rule questions in other words** | "What was the leave limit **before April 2026**?" has none of our phrases, so the old rules stay hidden | Add phrases to `OLD_RULE_WORDS` when you see real questions like this |
| 3 | **The best chunk is not always first** | The right answer is in the top 4, but sometimes in place 2 or 3 | **Re-ranking**: a second model puts the top results in a better order |
| 4 | **Follow-up questions** | "And for G5?" makes no sense without the question before it | Rewrite the question using the chat history |

---

## 7. Next step: Step 6 (generation)

Your generator must use the new retriever. Two changes:

1. **Import the new file:** `from retriever_v2 import retrieve, build_context, source_label`
2. **Tell the LLM about the version header**, so it knows that "ARCHIVED old policy" means an old rule.

The code for both is in **Phase F1** of the Step 7 guide (`generator_v2.py`).

> Your Streamlit app (Step 8) has its own copy of this code in `rag_engine.py`. It's already updated to `technova_v2`.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Retriever** | Code that takes a question and returns the best matching chunks. |
| **Metadata filter (`where`)** | Search only the chunks whose labels match. |
| **`$ne`** | "Not equal", e.g. version is not `archived`. |
| **Similarity score** | How close two meanings are. Higher = better. |
| **`TOP_K`** | How many chunks to bring back (here 4). |
| **`MIN_SCORE`** | Chunks below this score are dropped (here 0.60). |
| **Test set** | Questions with known answers, used to measure the retriever. |
| **Hybrid search** | Search by meaning and by exact words together. |
