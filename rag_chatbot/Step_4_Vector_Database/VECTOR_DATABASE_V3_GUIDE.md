# Step 4 (v3): Vector Database for the v3 Chunks

In Step 3 (v3) you made embeddings for **1,965 chunks** (`embeddings_v3.jsonl`).

In this step we put them into ChromaDB, in a **new collection**: `technova_v3`. The code is almost the same as v2. Only 3 small things are new.

> For the basics, see [VECTOR_DATABASE_GUIDE.md](VECTOR_DATABASE_GUIDE.md). For v2, see [VECTOR_DATABASE_V2_GUIDE.md](VECTOR_DATABASE_V2_GUIDE.md).

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ⏭️ 4. VECTOR DATABASE ──► 5. RETRIEVER
   (+ Excel)          (chunks_v3)        (embeddings_v3.jsonl)   (collection technova_v3)
```

| | Input | Output |
|---|---|---|
| v2 | `embeddings_v2.jsonl` (1,460 rows) | collection `technova_v2` |
| **v3** | **`embeddings_v3.jsonl` (1,965 rows)** | **collection `technova_v3`** (new) |

---

## 1. What is different this time?

**1. A third collection in the same database.** The old ones stay, so you can always go back:

```
chroma_db/
├── technova_policies     ◄── v1: 419 chunks   (not touched)
├── technova_v2           ◄── v2: 1,460 chunks (not touched, the app still uses it)
└── technova_v3           ◄── v3: 1,965 chunks (NEW)
```

**2. Excel chunks.** They have:

| Label | Value | What it means |
|---|---|---|
| `doc_type` | `xlsx` | A new file type |
| `version` | `reference` | **Never** hidden by the old-rules filter |
| `page` | `0` | No page, so we show the **section** (the sheet name) |

**3. Two small code changes:**

| | v2 | v3 | Why |
|---|---|---|---|
| Adding chunks | All at once | **In batches of 500** | Safe when the data grows (section 3.4) |
| Searching | Question as it is | **Question prefix** in front | Better search (Step 3 v3 guide) |

---

## 2. Install

Nothing new.

---

## 3. Build it step by step

Open `rag_chatbot/Step_4_Vector_Database/step4vector.ipynb` and add these cells at the end.

### Step 3.1: Load the rows from Step 3

```python
import json
from pathlib import Path

INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v3.jsonl")     # the v3 file

rows = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

print("Rows loaded:", len(rows))
print("Keys:", list(rows[0].keys()))
```

You should see:

```
Rows loaded: 1965
Keys: ['chunk_id', 'text', 'metadata', 'embedding']
```

### Step 3.2: Open the database

```python
import chromadb

client = chromadb.PersistentClient(path="chroma_db")      # the same folder as before

for c in client.list_collections():
    print(c.name, "->", c.count())
```

You should see your two old collections (the order may be different):

```
technova_v2 -> 1460
technova_policies -> 419
```

> Nothing printed? Then the notebook is in the wrong folder. It must be in `Step_4_Vector_Database`, next to `chroma_db`.

### Step 3.3: Create the new collection

```python
COLLECTION_NAME = "technova_v3"           # NEW name, so the old collections stay safe

existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME in existing:
    client.delete_collection(COLLECTION_NAME)       # only deletes technova_v3 from an earlier run
    print("Deleted the earlier", COLLECTION_NAME)

collection = client.create_collection(
    name=COLLECTION_NAME,
    configuration={"hnsw": {"space": "cosine"}},    # compare meanings with cosine similarity
)

print("Created:", collection.name)
```

You should see: `Created: technova_v3`.

- When you run it a **second** time, you'll also see `Deleted the earlier technova_v3`. That's fine: it starts fresh, so chunks are never added twice.
- ⚠️ **Check the name before you run it.** If you write `technova_v2` here, the collection the app uses today is deleted.

### Step 3.4: Add the chunks in batches

```python
BATCH_SIZE = 500

for start in range(0, len(rows), BATCH_SIZE):
    batch = rows[start:start + BATCH_SIZE]            # rows 0-499, then 500-999, ...
    collection.add(
        ids=[row["chunk_id"] for row in batch],
        documents=[row["text"] for row in batch],
        metadatas=[row["metadata"] for row in batch],
        embeddings=[row["embedding"] for row in batch],
    )
    print(f"Added rows {start} to {start + len(batch) - 1}")

print("Chunks in database:", collection.count())
```

You should see:

```
Added rows 0 to 499
Added rows 500 to 999
Added rows 1000 to 1499
Added rows 1500 to 1964
Chunks in database: 1965
```

**Why batches?** ChromaDB accepts at most **5,461** records in one `add` (check with `client.get_max_batch_size()`). We have 1,965, so one `add` would still work today. But when you add more documents, it would suddenly fail. Batches of 500 always work.

- `rows[start:start + BATCH_SIZE]` = a **slice**: 500 rows from position `start`. The last batch is smaller (465).

### Step 3.5: Check that the labels are there

```python
for version in ["current", "archived", "reference"]:
    print(version, "->", len(collection.get(where={"version": version})["ids"]))

for doc_type in ["pdf", "docx", "xlsx"]:
    print(doc_type, "->", len(collection.get(where={"doc_type": doc_type})["ids"]))
```

You should see:

```
current -> 1480
archived -> 325
reference -> 160
pdf -> 1293
docx -> 640
xlsx -> 32
```

These numbers are the same as in Step 2 (v3). So every chunk arrived, with its labels.

---

## 4. Search the database

### Step 4.1: A search function, now with the question prefix

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")       # the SAME model as Step 3!

QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "
NO_OLD_RULES = {"version": {"$ne": "archived"}}


def search(question, where=NO_OLD_RULES):
    question_vector = model.encode(QUESTION_PREFIX + question, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=3,
        where=where,
    )

    print("\nQ:", question)
    for meta, distance in zip(results["metadatas"][0], results["distances"][0]):
        if meta["page"] == 0:               # Word or Excel: no page number
            place = meta["section"]
        else:                               # PDF
            place = f"{meta['section']} (page {meta['page']})"
        print(f"  {distance:.3f} | {meta['version']} | {meta['source']} | {place}")
```

Two changes from v2:

1. **`QUESTION_PREFIX + question`**: the prefix goes in front of the question only (the chunks were embedded without it).
2. **`where=NO_OLD_RULES` by default**: old 2025 rules are hidden unless you pass `where=None`.

Remember: Chroma gives the **distance**, so **smaller = better**.

### Step 4.2: Ask an Excel question

```python
search("What are the holidays in Pune in 2026?")
```

**Real result:**

```
Q: What are the holidays in Pune in 2026?
  0.244 | reference | Holiday_and_Overtime_Policy.xlsx | Holiday Calendar
  0.250 | reference | Holiday_and_Overtime_Policy.xlsx | Holiday Calendar
  0.262 | reference | Holiday_and_Overtime_Policy.xlsx | Holiday Calendar
```

✅ This was impossible in v2: the holiday calendar wasn't in the database.

- The Excel chunks are `reference`, so the `NO_OLD_RULES` filter **keeps** them.

### Step 4.3: The old-rules filter still works

```python
search("How many casual leave days do I get in a year?")
```

**Real result:**

```
Q: How many casual leave days do I get in a year?
  0.181 | current | Leave_Policy.pdf | 4.1 Casual Leave (CL) (page 11)
  0.211 | current | Leave_Policy.pdf | 19.1 Entitlements (page 29)
  0.253 | current | Leave_Policy.pdf | 3.3 Half-day leave (page 10)
```

✅ Only `current` rules. The old 2025 chunk (7 days) is hidden.

**When the user asks about 2025**, turn the filter off:

```python
search("How many casual leave days did we get in 2025?", where=None)
```

```
Q: How many casual leave days did we get in 2025?
  0.246 | current | Leave_Policy.pdf | 4.1 Casual Leave (CL) (page 11)
  0.252 | archived | Leave_Policy.pdf | B3.1 Casual Leave (CL) (page 41)
  0.255 | reference | Leave_Policy.pdf | C1. Version Comparison: 2025 (v3.0) and 2026 (v4.0) (page 48)
```

Now the old rule (`archived`) and the comparison table appear. In Step 5, the retriever turns the filter off **automatically** when the question has words like "2025" or "old policy".

### Step 4.4: Search only the Excel sheets (for testing)

```python
search("What are the income tax slabs in the new regime?", where={"doc_type": "xlsx"})
```

```
Q: What are the income tax slabs in the new regime?
  0.262 | reference | Salary_Structure.xlsx | Tax Slabs
  0.277 | reference | Salary_Structure.xlsx | Tax Slabs
  0.335 | reference | Salary_Structure.xlsx | Assumptions
```

> ⚠️ Use `doc_type` filters only for **testing**. In the chatbot, a wrong filter hides the right answer.

### Step 4.5: What meaning search alone gets wrong

```python
search("What is the overtime rate for G1 employees?")
```

```
Q: What is the overtime rate for G1 employees?
  0.274 | current | Bonus_Increment_Policy.docx | 29.12 Statutory bonus for a G1 employee
  0.297 | reference | Holiday_and_Overtime_Policy.xlsx | OT Rules
  0.303 | current | Leave_Policy.pdf | 4.11 Compensatory Off (page 13)
```

The right chunk (`OT Rules`) is only **second**. The first one is about **bonus**: it matched "G1 employee", not "overtime".

This is the limit of the database alone. In **Step 5**, the v3 retriever adds **word search** (it finds the exact word "overtime") and a **re-ranker**, which reads the question and each chunk **together**. Try this same question there and compare.

---

## 5. The complete simple file

This file only **builds** the database (steps 3.1 to 3.4). Save it as `rag_chatbot/Step_4_Vector_Database/simple_vector_db_v3.py` if you prefer a script.

```python
"""
SIMPLE VECTOR DATABASE (v3)
1. Load the chunks + embeddings from Step 3 (embeddings_v3.jsonl)
2. Open the ChromaDB database in the chroma_db folder
3. Create a fresh collection called technova_v3 (old collections are not touched)
4. Add every chunk in batches of 500: id, text, metadata and embedding
"""
import json
from pathlib import Path

import chromadb

INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v3.jsonl")
DB_FOLDER = "chroma_db"
COLLECTION_NAME = "technova_v3"
BATCH_SIZE = 500


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    rows = load_rows(INPUT_FILE)
    print("Rows loaded:", len(rows))

    client = chromadb.PersistentClient(path=DB_FOLDER)

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        collection.add(
            ids=[row["chunk_id"] for row in batch],
            documents=[row["text"] for row in batch],
            metadatas=[row["metadata"] for row in batch],
            embeddings=[row["embedding"] for row in batch],
        )

    for c in client.list_collections():
        print(c.name, "->", c.count())


if __name__ == "__main__":
    main()
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_4_Vector_Database
..\..\ragenv\Scripts\python.exe simple_vector_db_v3.py
```

You should see (the order may be different):

```
Rows loaded: 1965
technova_v3 -> 1965
technova_v2 -> 1460
technova_policies -> 419
```

> 💡 The v3 guide's `build_database_v3.py` does Step 3 **and** Step 4 in one script. If you did these step guides, you **don't** need it.

---

## 6. Always CHECK the database

**Restart the kernel**, then run this. It proves the data was really saved on disk:

```python
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("technova_v3")          # get = open an existing collection

print("Chunks    :", collection.count())
print("Similarity:", collection.configuration["hnsw"]["space"])

record = collection.get(ids=["Holiday_and_Overtime_Policy.xlsx_OT_Rules_c0"])
print(record["documents"][0][:120])
print(record["metadatas"][0]["doc_type"], "|", record["metadatas"][0]["version"])

for c in client.list_collections():
    print(c.name, "->", c.count())
```

You should see:

```
Chunks    : 1965
Similarity: cosine
Holiday and Overtime Policy | Reference | OT Rules
Rule: OT-eligible grades; 2025 (v3.0): G1-G3; 2026 (v4.0): G1-G3
Rule: Comp-off only; 2025 (v3
xlsx | reference
technova_v3 -> 1965
technova_v2 -> 1460
technova_policies -> 419
```

**Checklist:**

- [ ] `technova_v3` has **1965** chunks
- [ ] Similarity = **cosine**
- [ ] The Excel record is there, with `xlsx | reference`
- [ ] `technova_v2` still has **1460** and `technova_policies` still has **419**
- [ ] Running the build again still gives **1965**, not 3930

---

## 7. What this version does NOT handle yet

| # | Issue | In simple words | Fix |
|---|---|---|---|
| 1 | **Exact words and names** | "overtime for G1" finds a G1 **bonus** chunk first | Word search (BM25) + re-ranking: v3 Step 5 |
| 2 | **Old-rule questions** | The filter must be turned off by hand | The v3 retriever does it automatically (words like "2025", "old") |
| 3 | **Full rebuild each time** | One changed document = all 1,965 chunks again | `collection.upsert` adds or updates only some chunks |
| 4 | **The app still uses v2** | The Streamlit app reads `technova_v2` | v3 guide, Step 7 |

---

## 8. Next step: Step 5 (retriever)

The database is ready. Now the **v3 retriever**: meaning search + word search + re-ranking + cut-off.

It's in the v3 guide, **Step 3: The new retriever**: [`Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md`](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md). It opens `technova_v3`.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Collection** | A named group of records in the database, like a table. |
| **Batch** | A group of records added together (here 500). |
| **Slice (`rows[a:b]`)** | The rows from position `a` up to (not including) `b`. |
| **Metadata filter (`where`)** | Search only the chunks whose labels match. |
| **`$ne`** | "Not equal", e.g. version is not `archived`. |
| **Distance** | How far apart two meanings are. Smaller = better. |
| **`get`** | Fetch records by ID or label, without searching by meaning. |
| **`query`** | Search by meaning: find the chunks closest to a question. |
| **Question prefix** | A fixed sentence put in front of the **question** only, for `bge` models. |
