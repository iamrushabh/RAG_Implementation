# Step 4: Vector Database, a Beginner Guide

In Step 3 we turned **419 chunks** into embeddings (384 numbers each) and saved them in `Step_3_Embeddings/output/embeddings.jsonl`.

In this step we put everything into a **vector database**: a place built to **store** embeddings and **search** them by meaning, quickly. We use **ChromaDB**, which is free, runs on your laptop, and saves everything in a normal folder. There is no server to set up and no account needed.

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ⏭️ 4. VECTOR DATABASE ──► 5. ASK QUESTIONS
                                        (embeddings.jsonl)     (chroma_db folder)
```

| | Input | Output |
|---|---|---|
| **Step 4** | `Step_3_Embeddings/output/embeddings.jsonl` (419 rows) | `Step_4_Vector_Database/chroma_db/` (a folder that **is** the database) |

---

## 1. Why do we need a vector database? Isn't the JSON file enough?

In the Step 3 "sneak preview" we already searched using the JSON file. So why add a database?

| | JSON file (Step 3) | Vector database (Step 4) |
|---|---|---|
| Loading | Read **all** 4 MB into memory **every time** | Opens instantly. Data is already stored and organised |
| Searching | Compare the question with **every** chunk, one by one | Uses a smart **index** to jump to the closest chunks |
| Filtering | Write your own `if` code | Built in: `where={"category": "HR Policies"}` |
| 419 chunks | Fine | Fine |
| 1,000,000 chunks | 😫 Very slow, and may not fit in memory | ✅ Still fast |
| Adding or deleting one chunk | Rewrite the whole file | One command |

> **Analogy:** the JSON file is like a **pile of papers**: to find something, you read every page.
> A vector database is like a **library with a catalogue**: you go straight to the right shelf.

With only 419 chunks you won't *feel* the speed difference. But this is how every real RAG system works, so we learn it now while the data is small.

---

## 2. Five words you need to know

ChromaDB organises data like this:

```
chroma_db/                         ◄── the DATABASE (a folder on your disk)
└── technova_policies              ◄── a COLLECTION (like a table in Excel, or a folder of records)
    ├── record 1
    │   ├── id:         "Leave_Policy.pdf_p12_c0"
    │   ├── document:   "4.3 Earned Leave (EL) Earned leave accrues at 1.5 days ..."
    │   ├── metadata:   {"source": "Leave_Policy.pdf", "category": "HR Policies", "page": 12, ...}
    │   └── embedding:  [-0.0144, 0.0873, 0.0373, ... 384 numbers]
    ├── record 2
    └── ... 419 records
```

| ChromaDB word | Means | Comes from our file |
|---|---|---|
| **Collection** | A named group of records, like one table | We name it `technova_policies` |
| **id** | Unique name of a record | `chunk_id` |
| **document** | The text | `text` |
| **metadata** | Labels used for filtering and citations | `metadata` |
| **embedding** | The 384 numbers | `embedding` |

Notice that the database has **the same 4 things** we already have in each row of `embeddings.jsonl`. We're just moving them into a better home. (This is what I meant when I said the vector database always keeps the chunk and its embedding together.)

---

## 3. Install ChromaDB

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install chromadb
```

> ✅ I have **already installed it** in `ragenv` (version 1.5.9) and added it to `requirements.txt`.
> **Restart your notebook kernel** so it can see the new library.

---

## 4. Build it step by step

Create a new notebook: `rag_chatbot/Step_4_Vector_Database/step4vectordb.ipynb`.

### Step 4.1: Load the rows from Step 3

```python
import json
from pathlib import Path

# The notebook is in rag_chatbot/Step_4_Vector_Database, so "../" goes up to rag_chatbot
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings.jsonl")

print("Looking for:", INPUT_FILE.resolve())
print("File exists?", INPUT_FILE.exists())

rows = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

print("Rows loaded:", len(rows))
print("Keys:", list(rows[0].keys()))
```

**You should see:** `Rows loaded: 419` and `Keys: ['chunk_id', 'text', 'metadata', 'embedding']`.

### Step 4.2: Create (open) the database

```python
import chromadb

DB_FOLDER = Path("chroma_db")

client = chromadb.PersistentClient(path=str(DB_FOLDER))

print("Database folder:", DB_FOLDER.resolve())
```

- **`client`** is your **connection** to the database. Everything you do goes through it.
- **`PersistentClient`** means *"save the data on disk"*, in the `chroma_db` folder. If the folder doesn't exist, Chroma **creates** it. If it already exists, Chroma **opens** it.
- `str(DB_FOLDER)`: Chroma wants the path as normal text, so we convert it.

> **"Persistent"** means *it stays*. You can close VS Code, restart your laptop, and the data is still there. (Chroma also has `chromadb.Client()`, which keeps everything **only in memory** and loses it when Python stops. We don't want that.)

### Step 4.3: Create the collection (fresh every time)

```python
COLLECTION_NAME = "technova_policies"

# If the collection already exists from an earlier run, delete it and start fresh
existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME in existing:
    client.delete_collection(COLLECTION_NAME)
    print("Deleted old collection")

collection = client.create_collection(
    name=COLLECTION_NAME,
    configuration={"hnsw": {"space": "cosine"}},   # compare meanings with cosine similarity
)

print("Collection created:", collection.name)
```

**Why delete and re-create?** The database must always match `embeddings.jsonl` **exactly**. If you change the chunk size in Step 2 and re-run everything, old chunks with old IDs would otherwise **stay in the database** and mix with the new ones. Starting fresh each time avoids this.

**What is `"space": "cosine"`?** It tells Chroma **how to measure "closeness"**. We use **cosine**, the same similarity we used in Step 3.

> ⚠️ **Always set this!** If you leave it out, Chroma uses a different measure (`"l2"`, a kind of straight-line distance) by default. Search would still run, but the scores would no longer mean the same as in Step 3.

> **What is `hnsw`?** It's the name of the **smart index** (the "library catalogue") that makes search fast. You don't need to understand how it works. Just know that it's why vector databases are fast.

### Step 4.4: Add all chunks to the collection

```python
collection.add(
    ids=[row["chunk_id"] for row in rows],
    documents=[row["text"] for row in rows],
    metadatas=[row["metadata"] for row in rows],
    embeddings=[row["embedding"] for row in rows],
)

print("Chunks in database:", collection.count())
```

- We give Chroma **4 lists**, all in the **same order**: item 1 of each list belongs to chunk 1, and so on.
- **We give Chroma our own embeddings** (from Step 3). Chroma could also make embeddings itself with its own built-in model, but then they wouldn't match the model we use for questions. **We stay in control of the model.**

**You should see:** `Chunks in database: 419` ✅

### Step 4.5: Look inside the database

Get one record back by its ID:

```python
record = collection.get(ids=["Leave_Policy.pdf_p12_c0"])

print(record["ids"])
print(record["metadatas"])
print(record["documents"][0][:150])
```

**You should see** the earned-leave chunk with its metadata (`source`, `category`, `page`, `chunk_index`).

Now look at the folder `Step_4_Vector_Database/chroma_db/`. You'll see a file `chroma.sqlite3` and a folder with a long random name. **That is your database.** Don't edit these files by hand. Always go through `client` and `collection`.

---

## 5. Search the database (by meaning)

This is the moment everything comes together. To search, we:

1. Turn the **question** into 384 numbers using the **same model as Step 3**.
2. Ask Chroma for the **closest** chunks.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")    # SAME model as Step 3!

question = "How many weeks of maternity leave do I get?"
question_vector = model.encode(question, normalize_embeddings=True).tolist()

results = collection.query(
    query_embeddings=[question_vector],   # a list, because you could ask several questions at once
    n_results=3,                          # how many chunks to bring back
)

for chunk_id, text, meta, distance in zip(
    results["ids"][0],
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
):
    print(f"distance {distance:.3f} | {chunk_id} | page {meta['page']}")
    print("   ", text[:100])
```

**Why `[0]` everywhere?** `query` can take **several questions** at once, so every result is a "list of lists": one inner list per question. We asked only 1 question, so we take `[0]`, the results for the first (and only) question.

**Real results on your data:**

```
distance 0.164 | Leave_Policy.pdf_p41_c2 | page 41
distance 0.174 | Leave_Policy.pdf_p12_c1 | page 12
distance 0.202 | Leave_Policy.pdf_p40_c2 | page 40
```

### Distance vs similarity: a small but important thing

Chroma gives back **distance**, not similarity:

```
distance = 1 − similarity
```

| | Similarity (Step 3) | Distance (Chroma) |
|---|---|---|
| Very close in meaning | High, e.g. 0.836 | **Low**, e.g. 0.164 |
| Unrelated | Low | **High** |

> **For distance, smaller = better.** Chroma already sorts the results from best to worst.

Check: 1 − 0.164 = **0.836**. That is **exactly** the score we got in the Step 3 preview. ✅ The database gives the same answer as our manual search, just faster and better organised.

---

## 6. Filtering with metadata (why we made metadata!)

You can tell Chroma to **only search some chunks** using `where=`:

```python
results = collection.query(
    query_embeddings=[question_vector],
    n_results=3,
    where={"category": "HR Policies"},      # only search chunks from the HR Policies folder
)
```

Other examples:

```python
where={"source": "Leave_Policy.pdf"}         # only one PDF
where={"page": {"$gt": 6}}                   # only pages after page 6 ($gt = "greater than")
```

### ⚠️ Lesson 1 from your data: a wrong filter gives wrong results

I asked the maternity question but filtered on the **wrong** category:

```python
where={"category": "Employee Benefits"}
```

```
distance 0.305 | Health_Insurance_Policy.pdf_p18_c1    ← about insurance claims ❌
distance 0.338 | Health_Insurance_Policy.pdf_p24_c1    ← about insurance payouts ❌
distance 0.340 | PF_and_Gratuity_Guidelines.pdf_p12_c1 ← about gratuity ❌
```

Maternity leave is in `Leave_Policy.pdf`, which is in the **HR Policies** folder, so the filter **hid the right answer**. Chroma still returns "the best of what's left", even if it's bad. Notice the distances: around **0.30**, much worse than the **0.16** before.

> **Rule:** filters make search **more precise**, but only if they're right. When unsure, **don't filter**. Also, a high distance is a warning sign that the answer probably isn't there.

### ⚠️ Lesson 2 from your data: the chatbot only knows what you put in

```
Q: What happens to my laptop when I leave the company?
distance 0.341 | Leave_Policy.pdf_p45_c2          ← about holidays ❌
distance 0.343 | Resignation_Policy.pdf_p14_c0    ← about termination
distance 0.344 | Employee_Handbook.pdf_p18_c1     ← about personal data ❌
```

The real answer is in **`Laptop_and_Asset_Policy.docx`**, a **Word file**. We only ingested **PDFs** in Step 1, so that answer is **not in the database at all**. No search can find it.

> This is the **"DOCX and Excel files"** item from our improvement list, and now you've seen why it matters. Notice the distances again: around **0.34**, a sign of a weak match.

---

## 7. The complete simple file

You can use it as a notebook or save it as `rag_chatbot/Step_4_Vector_Database/simple_vector_db.py`.

```python
"""
SIMPLE VECTOR DATABASE
----------------------
1. Load the chunks + embeddings made in Step 3 (embeddings.jsonl)
2. Open (or create) a ChromaDB database saved in the chroma_db folder
3. Create a fresh collection that compares meanings with cosine similarity
4. Add every chunk: id, text, metadata and embedding
"""
import json
from pathlib import Path

import chromadb


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings.jsonl")   # made in Step 3
DB_FOLDER = Path("chroma_db")                                         # the database lives here
COLLECTION_NAME = "technova_policies"


# ---------------------------------------------------------------
# Step A: load the rows from Step 3
# ---------------------------------------------------------------
def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------
# Step B: build the database
# ---------------------------------------------------------------
def main():
    rows = load_rows(INPUT_FILE)
    print(f"Rows loaded: {len(rows)}")

    client = chromadb.PersistentClient(path=str(DB_FOLDER))

    # start fresh, so the database always matches embeddings.jsonl exactly
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    collection.add(
        ids=[row["chunk_id"] for row in rows],
        documents=[row["text"] for row in rows],
        metadatas=[row["metadata"] for row in rows],
        embeddings=[row["embedding"] for row in rows],
    )

    print(f"Chunks in database: {collection.count()}")
    print(f"Saved in: {DB_FOLDER.resolve()}")


if __name__ == "__main__":
    main()
```

### How to run it (as a script)

```bash
cd rag_chatbot\Step_4_Vector_Database
..\..\ragenv\Scripts\python.exe simple_vector_db.py
```

### What you should see

I ran this on your `embeddings.jsonl` (twice, to check that re-running is safe):

```
Rows loaded: 419
Chunks in database: 419
Saved in: ...\Step_4_Vector_Database\chroma_db
```

The second run also gives **419**, not 838, thanks to the "delete and re-create" step. The database folder is about **7 MB**.

---

## 8. Always CHECK the database

Run this in a **new** notebook cell (or after restarting the kernel) to prove the data was really **saved to disk**:

```python
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("technova_policies")    # get = open an EXISTING collection

print("Chunks:", collection.count())
print("Similarity type:", collection.configuration["hnsw"]["space"])
```

**Checklist:**

- [ ] `Chunks: 419` (still there after a restart)
- [ ] `Similarity type: cosine`
- [ ] `collection.get(ids=["Leave_Policy.pdf_p12_c0"])` returns the earned-leave text
- [ ] The maternity question gives distance **0.164** for the top result
- [ ] Re-running the build script still gives **419** (not 838)

> **`create_collection` vs `get_collection`:**
> - **create**: makes a **new** collection (used when **building**, in this step)
> - **get**: opens one that **already exists** (used when **searching**, in Step 5)

---

## 9. What this simple version does NOT handle yet

| # | Improvement | In simple words |
|---|---|---|
| 1 | **Ask questions and get answers** (Step 5, next) | Right now we get back *chunks*. Step 5 gives those chunks to an **LLM**, which writes a proper answer in plain language, with sources. |
| 2 | **DOCX and Excel files** | The laptop question shows it: answers in Word and Excel files are missing. |
| 3 | **Old vs new rules** | Add a `version` field to the metadata, then use `where={"version": "current"}`. Filtering will fix the Part A / Part B problem. |
| 4 | **Update instead of rebuild** | We rebuild everything each time. Big systems only add or update the changed chunks (`collection.upsert`). |
| 5 | **A database server** | ChromaDB in a folder is perfect for learning and small projects. Big apps use a database server (Chroma server, Qdrant, pgvector, ...). The ideas are the same. |

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Vector database** | A database built to store embeddings and search them by meaning, fast. |
| **ChromaDB** | The free vector database we use. It runs on your laptop and saves to a folder. |
| **Client** | Your connection to the database. |
| **PersistentClient** | A client that **saves data on disk**, so it's still there after Python stops. |
| **Collection** | A named group of records inside the database, like a table. |
| **Record** | One chunk in the database: id + document + metadata + embedding. |
| **Query** | A search: "give me the chunks closest to this question". |
| **`n_results`** | How many chunks the search brings back. |
| **Distance** | How far apart two meanings are. **Smaller = better.** Here, distance = 1 − similarity. |
| **`where` filter** | Search only records whose metadata matches, e.g. one category. |
| **Index (HNSW)** | The "library catalogue" that makes search fast. |
| **Cosine** | The way we measure closeness of meaning (same as Step 3). |
