# Step 5: The Retriever, a Beginner Guide

In Step 4 we stored **419 chunks** in a ChromaDB vector database (`Step_4_Vector_Database/chroma_db`).

In this step we build the **retriever**: a small, reusable piece of code that takes **any question** and gives back the **best matching chunks**, with their source and page. This is the **"R"** in **R**AG (**R**etrieval-Augmented Generation).

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ⏭️ 5. RETRIEVER ──► 6. GENERATION
                                                                              (find the chunks)   (LLM writes the answer)
```

We split "asking questions" into **two steps**, so each one stays simple:

| Step | Job | Needs an LLM? |
|---|---|---|
| **5. Retriever** (this step) | Question → the **best chunks** | ❌ No |
| **6. Generation** (next) | Question + chunks → a **written answer** with sources | ✅ Yes |

> **Why separate them?** If the chatbot gives a bad answer later, you need to know **why**: did the retriever bring the **wrong chunks**, or did the LLM **misread good chunks**? Testing the retriever alone answers that.

---

## 1. What does a retriever do?

```
 "How many weeks of maternity leave do I get?"
                    │
                    ▼
   ① Turn the question into 384 numbers      (same model as Step 3!)
                    │
                    ▼
   ② Ask ChromaDB: "which chunks are closest?" (Step 4)
                    │
                    ▼
   ③ Drop weak matches                        (score too low = probably unrelated)
                    │
                    ▼
   ④ Return the best chunks:
       1. score 0.836 | Leave_Policy.pdf, page 41 | "...entitled to 26 weeks of paid maternity leave..."
       2. score 0.826 | Leave_Policy.pdf, page 12 | "...entitled to 26 weeks of paid maternity leave..."
       ...
```

You already did ① and ② in the Step 4 guide. In this step we **package** them into one clean function, `retrieve(question)`, add ③, and **test how good the search really is**.

---

## 2. Build it step by step

Create a notebook: `rag_chatbot/Step_5_Retriever/step5retriever.ipynb`.

### Step 2.1: Open the model and the database

```python
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# The notebook is in rag_chatbot/Step_5_Retriever, so "../" goes up to rag_chatbot
DB_FOLDER = Path("../Step_4_Vector_Database/chroma_db")
COLLECTION_NAME = "technova_policies"
MODEL_NAME = "BAAI/bge-small-en-v1.5"        # MUST be the same model as Step 3

print("Database exists?", DB_FOLDER.exists())

model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = client.get_collection(COLLECTION_NAME)    # GET: open the existing collection

print("Chunks in database:", collection.count())
```

**You should see:** `Database exists? True` and `Chunks in database: 419`.

> ⚠️ Use **`get_collection`** here, **not** `create_collection`. We only want to **read** the database that Step 4 built. We don't want to build a new one.

### Step 2.2: The `retrieve` function

This is the heart of this step:

```python
TOP_K = 4            # how many chunks to bring back
MIN_SCORE = 0.60     # ignore chunks less similar than this


def retrieve(question, top_k=TOP_K, min_score=MIN_SCORE):
    # ① question -> 384 numbers (same model + normalize, exactly like Step 3)
    question_vector = model.encode(question, normalize_embeddings=True).tolist()

    # ② ask ChromaDB for the closest chunks
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=top_k,
    )

    # ③ + ④ keep only good matches, in a simple format
    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1 - distance              # distance -> similarity (higher = better)
        if score < min_score:
            continue                      # too weak, probably not about the question

        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta["source"],
            "page": meta["page"],
            "category": meta["category"],
            "text": text,
        })
    return found
```

Two things are new compared to Step 4:

- **`score = 1 - distance`**: Chroma gives **distance** (smaller = better), which is confusing. We convert it back to **similarity** (higher = better), so **all our numbers point the same way**.
- **The result is a simple list of dictionaries.** Step 6 doesn't need to know anything about Chroma's `[0]`-lists. It just gets clean chunks with `source`, `page`, `score` and `text`.

### Step 2.3: Print the results nicely

```python
def show_results(question, found):
    print(f"\nQuestion: {question}")
    if not found:
        print("  No good match found.")
        return
    for i, chunk in enumerate(found, start=1):
        print(f"  {i}. score {chunk['score']}  |  {chunk['source']}, page {chunk['page']}")
        print(f"     {chunk['text'][:150]}...")


question = "How many weeks of maternity leave do I get?"
show_results(question, retrieve(question))
```

- `enumerate(found, start=1)` numbers the results from **1** instead of 0, which reads better for humans.

**Real output on your data:**

```
Question: How many weeks of maternity leave do I get?
  1. score 0.836  |  Leave_Policy.pdf, page 41
     has worked for at least 80 days in the 12 months before the expected date of delivery is entitled to 26 weeks of paid maternity leave...
  2. score 0.826  |  Leave_Policy.pdf, page 12
     before the expected date of delivery is entitled to 26 weeks of paid maternity leave, of which up to 8 weeks may be taken before delivery...
  3. score 0.798  |  Leave_Policy.pdf, page 40
     Commissioning Mother Leave 12 weeks On eligibility n/a No Women adopting a child under 3 months...
  4. score 0.789  |  Leave_Policy.pdf, page 29
     3. Approve, reject with reason, or 'Send back' for changes. Tip: Bulk approval is available...      ← not about maternity!
```

Notice result **4**: it scored **0.789** but is about **approving leave requests**, not maternity. **A high score doesn't guarantee the chunk is relevant.** The retriever finds chunks that are *close in meaning*, and "leave approval" is close to "maternity leave". That's normal. In Step 6 the LLM will read all 4 chunks and use only the useful ones.

---

## 3. The two settings: `TOP_K` and `MIN_SCORE`

### `TOP_K`: how many chunks to bring back

| Too few (e.g. 1) | Too many (e.g. 20) |
|---|---|
| If the best chunk is wrong, the answer is lost | The LLM gets lots of unrelated text (noise), which costs more and can confuse it |

**Real example: why not just 1?**

```
Question: On which date is salary credited every month?
  1. Leave_Policy.pdf, page 43        ← about leave being "credited" ❌ (the word matched, the meaning didn't)
  ...
  (Payroll_Guidelines.pdf is in the top 4)  ✅
```

The **best** chunk was wrong, but the right one was in the **top 4**. With `TOP_K = 1`, the chatbot would have failed. We use **`TOP_K = 4`**, a common starting point.

### `MIN_SCORE`: the "is this even related?" filter

I asked your database **related** and **unrelated** questions and wrote down the **best score** of each:

| Question | Best score | |
|---|---|---|
| Maternity leave weeks | 0.836 | ✅ related |
| Withdraw resignation | 0.777 | ✅ related |
| Earned leave per year | 0.768 | ✅ related |
| Raise an IT ticket | 0.700 | ✅ related (lowest of the related ones) |
| *What happens to my laptop when I leave?* | *0.659* | ⚠️ answer is in a **DOCX** we never ingested |
| Recipe for chocolate cake | 0.540 | ❌ unrelated |
| Capital of France | 0.460 | ❌ unrelated |

Related questions scored **0.70 or more**, and unrelated ones **0.54 or less**. So we put the line in between: **`MIN_SCORE = 0.60`**.

```
0.40        0.50        0.60        0.70        0.80        0.90
 |-----------|-----------|-----------|-----------|-----------|
   France  Cake           ▲  Laptop    IT ticket   Maternity
   0.46    0.54        MIN_SCORE 0.66  0.70        0.84
   ❌ dropped              (0.60)      ✅ kept
```

**Real output:**

```
Question: What is the capital of France?
  No good match found.
```

✅ Now Step 6 can say **"I don't know"** instead of making up an answer from random chunks.

> ⚠️ **Be honest about the limits:** the laptop question (0.66) still passes the filter, even though its answer is not in the database. A score threshold catches **clearly off-topic** questions, not **every** missing answer. That's another reason Step 6 tells the LLM: *"if the sources don't contain the answer, say so."*

> **These numbers are for *our* data and *our* model.** If you change the model or the chunk size, measure again. Don't copy thresholds from the internet.

---

## 4. Test your retriever (the most important part!)

Don't just *hope* the search works. **Measure it.** Write down some questions **and where the answer really is**, then check.

```python
test_questions = [
    ("How many days of earned leave do I get in a year?",          "Leave_Policy.pdf"),
    ("How many weeks of maternity leave do I get?",                "Leave_Policy.pdf"),
    ("What percentage of salary goes to PF?",                      "PF_and_Gratuity_Guidelines.pdf"),
    ("Can I use ChatGPT or other AI tools for company work?",      "Data_Security_Policy.pdf"),
    ("How do I raise an IT support ticket?",                       "IT_Handbook.pdf"),
    ("What is the sum insured under the health insurance policy?", "Health_Insurance_Policy.pdf"),
    ("What are the standard working hours per day?",               "Attendance_Policy.pdf"),
    ("On which date is salary credited every month?",              "Payroll_Guidelines.pdf"),
    ("Can I withdraw my resignation after submitting it?",         "Resignation_Policy.pdf"),
    ("Who should I contact for a workplace grievance?",            "Employee_Handbook.pdf"),
]

found_count = 0
for question, expected_source in test_questions:
    found = retrieve(question)
    sources = [chunk["source"] for chunk in found]

    if expected_source in sources:
        found_count += 1
        print("✅", question)
    else:
        print("❌", question, "→ got:", sources)

print(f"\nExpected file found in top {TOP_K}: {found_count} / {len(test_questions)}")
```

**Real result on your data:**

```
✅ How many days of earned leave do I get in a year?
✅ How many weeks of maternity leave do I get?
✅ What percentage of salary goes to PF?
❌ Can I use ChatGPT or other AI tools for company work? → got: ['Employee_Handbook.pdf', 'Employee_Handbook.pdf', 'IT_Handbook.pdf', 'IT_Handbook.pdf']
✅ How do I raise an IT support ticket?
✅ What is the sum insured under the health insurance policy?
✅ What are the standard working hours per day?
✅ On which date is salary credited every month?
✅ Can I withdraw my resignation after submitting it?
✅ Who should I contact for a workplace grievance?

Expected file found in top 4: 9 / 10
```

### ⚠️ Lesson: check the TEXT, not only the file name

The ❌ above is **not really a failure**. Look at the text of the top chunk (`Employee_Handbook.pdf`, page 29):

> *"Q. Can I use ChatGPT-style tools for work? Use the company-approved AI assistant. Never put confidential, restricted or personal data into public AI tools."*

That **is** the correct answer. It's in the Employee Handbook's FAQ, not only in the Data Security Policy. **My expected answer was too strict, not the retriever.**

The same happened with the PF question. The top chunk came from `Payroll_Guidelines.pdf`, not the PF guidelines, but it says *"Employees contribute 12% of Basic to PF and TechNova contributes 12%"*. Also correct ✅.

**So the real score is 10 / 10 found in the top 4**, and 9 of 10 have a correct answer as the **first** result. (Only the salary-date question needs `TOP_K > 1`, as shown in section 3.)

> **Rule:** when a test "fails", **read the chunk** before blaming the retriever. Real documents repeat information in several places.

### Try it yourself

Add 5 questions **of your own** to `test_questions`, especially tricky ones that use **different words** than the policy does. Questions that fail teach you the most.

---

## 5. An experiment that did NOT help (and that's useful to know)

In the Step 3 guide I mentioned that `bge` models *may* work better if questions start with a special phrase:

```python
"Represent this sentence for searching relevant passages: " + question
```

**I tested it on your 10 questions.** Result: **no improvement.** It found exactly the same files, with slightly **lower** scores. So we **don't** use it, and we keep things simple.

> **Lesson:** "tips" from documentation or blogs are **ideas to test**, not rules. Always measure on **your own** data.

---

## 6. Prepare the chunks for the LLM: `build_context`

In Step 6 we'll send the chunks to an LLM. The LLM needs them as **one block of text**, with a **label** on each chunk so it can say where the answer came from:

```python
def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        header = f"[Source {i}: {chunk['source']}, page {chunk['page']}]"
        parts.append(header + "\n" + chunk["text"])
    return "\n\n".join(parts)


print(build_context(retrieve("Can I withdraw my resignation after submitting it?")))
```

**Real output (shortened):**

```
[Source 1: Resignation_Policy.pdf, page 6]
1. Quick Reference Card Topic Rule (v4.0, effective 1 April 2026) Section Acceptance 3 working days
Acceptance Withdrawal 7 days Withdrawal Exit salary 2 working days ...

[Source 2: Resignation_Policy.pdf, page 6]
standard path and HR accepts on day 5. 5. Withdrawal An employee may withdraw a resignation ...
...
```

This is exactly the text the LLM will read in Step 6. The `[Source 1: ...]` labels are how the chatbot will be able to say *"According to Resignation_Policy.pdf, page 6..."*.

---

## 7. The complete file: `retriever.py`

This time, save it **as a `.py` file**: `rag_chatbot/Step_5_Retriever/retriever.py`. **Step 6 will import it**, so you don't have to copy the code again.

```python
"""
SIMPLE RETRIEVER
----------------
Question in  ->  best matching chunks out.

1. Open the vector database from Step 4 and the embedding model from Step 3
2. Turn the question into 384 numbers (same model as the chunks!)
3. Ask ChromaDB for the closest chunks
4. Drop weak matches (score below MIN_SCORE)
5. Return the chunks as simple dictionaries
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                 # the Step_5_Retriever folder
DB_FOLDER = THIS_FOLDER.parent / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_policies"
MODEL_NAME = "BAAI/bge-small-en-v1.5"               # MUST be the same model as Step 3

TOP_K = 4            # how many chunks to bring back
MIN_SCORE = 0.60     # ignore chunks less similar than this


# ---------------------------------------------------------------
# Load once, when this file is opened
# ---------------------------------------------------------------
print("Loading embedding model and database...")
model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = client.get_collection(COLLECTION_NAME)
print(f"Ready. {collection.count()} chunks in the database.")


# ---------------------------------------------------------------
# Step A: find the best chunks for a question
# ---------------------------------------------------------------
def retrieve(question, top_k=TOP_K, min_score=MIN_SCORE):
    question_vector = model.encode(question, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=top_k,
    )

    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1 - distance              # turn distance into similarity (higher = better)
        if score < min_score:
            continue                      # too weak, probably not about the question

        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta["source"],
            "page": meta["page"],
            "category": meta["category"],
            "text": text,
        })
    return found


# ---------------------------------------------------------------
# Step B: print results in a readable way
# ---------------------------------------------------------------
def show_results(question, found):
    print(f"\nQuestion: {question}")
    if not found:
        print("  No good match found.")
        return
    for i, chunk in enumerate(found, start=1):
        print(f"  {i}. score {chunk['score']}  |  {chunk['source']}, page {chunk['page']}")
        print(f"     {chunk['text'][:150]}...")


# ---------------------------------------------------------------
# Step C: turn the chunks into one text block for the LLM (Step 6)
# ---------------------------------------------------------------
def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        header = f"[Source {i}: {chunk['source']}, page {chunk['page']}]"
        parts.append(header + "\n" + chunk["text"])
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

### Two things that are different from the notebook version

**1. `Path(__file__).parent` instead of `"../"`**

```python
THIS_FOLDER = Path(__file__).parent
DB_FOLDER = THIS_FOLDER.parent / "Step_4_Vector_Database" / "chroma_db"
```

Remember the Step 1 lesson: a relative path like `"../"` starts from **where the code is run**. Step 6 will **import** this file from a **different folder**, so `"../"` would point to the wrong place. `__file__` means *"the location of this .py file itself"*, so the path is **always** correct, wherever it is imported from.

> `__file__` only works in **`.py` files**, not in notebooks. That's why the notebook version (section 2) uses `"../"`.

**2. `if __name__ == "__main__":`**

The code under this line runs **only** when you run the file directly (`python retriever.py`). It does **not** run when another file imports it (`from retriever import retrieve`). So:
- **Run it directly:** you get a little question box to try the search.
- **Import it in Step 6:** you just get the functions, with no question box.

### How to run it

```bash
cd rag_chatbot\Step_5_Retriever
..\..\ragenv\Scripts\python.exe retriever.py
```

**Real session:**

```
Loading embedding model and database...
Ready. 419 chunks in the database.

Ask a question (or press Enter to quit): How many weeks of maternity leave do I get?
Question: How many weeks of maternity leave do I get?
  1. score 0.836  |  Leave_Policy.pdf, page 41
     has worked for at least 80 days in the 12 months before the expected date of delivery is entitled to 26 weeks...
  ...

Ask a question (or press Enter to quit): What is the capital of France?
Question: What is the capital of France?
  No good match found.

Ask a question (or press Enter to quit):
```

---

## 8. Checklist

- [ ] `collection.count()` shows **419**
- [ ] The maternity question gives **0.836** for the top result
- [ ] "What is the capital of France?" gives **No good match found**
- [ ] Your test gives **9 / 10** (and you **read** the ❌ chunk and agree it's actually correct)
- [ ] `build_context(...)` shows `[Source 1: ...]` labels
- [ ] `retriever.py` runs, and typing a question gives results

---

## 9. What this simple version does NOT handle yet

| # | Improvement | In simple words |
|---|---|---|
| 1 | **Generation** (Step 6, next) | Turn the chunks into a real, written answer with an LLM. |
| 2 | **Old vs new rules** | The maternity top result (page 41) is from **Part B, the old 2025 rules**. With a `version` label we could add `where={"version": "current"}` to the query. |
| 3 | **DOCX and Excel files** | The laptop question shows it: answers there can't be retrieved. |
| 4 | **Hybrid search** | Combine meaning search with **keyword** search, which helps with exact codes like `TN-HR-POL-002` or form names like `LV-01`. |
| 5 | **Re-ranking** | A second, smarter model re-orders the top results, which would push chunks like "leave approval" (result 4 above) down. |
| 6 | **A bigger test set** | 10 questions is a start. Real projects test 50 to 100. |

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Retriever** | The code that finds the best chunks for a question. The "R" in RAG. |
| **Retrieval** | The act of finding those chunks. |
| **`TOP_K`** | How many chunks to bring back (here 4). |
| **`MIN_SCORE`** | The lowest similarity we accept (here 0.60). Weaker chunks are dropped. |
| **Score** | Similarity between the question and a chunk. Higher = closer in meaning. |
| **Context** | The chunks, joined into one text, that the LLM reads to write its answer. |
| **Test set** | Questions where *you* know where the answer is, used to measure the retriever. |
| **`__file__`** | The location of the current `.py` file. Makes paths work from anywhere. |
| **`if __name__ == "__main__":`** | "Run this part only when the file is run directly, not when it's imported." |
