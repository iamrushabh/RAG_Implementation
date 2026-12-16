# Step 4 (v2): Vector Database for the Smart Chunks

In Step 3 you made embeddings for **1,460 smart chunks** (`embeddings_v2.jsonl`).

In this step we put them into **ChromaDB**, so we can search them quickly and **filter** them, for example to hide the old 2025 rules.

> New to ChromaDB? Read sections 1 and 2 of [VECTOR_DATABASE_GUIDE.md](VECTOR_DATABASE_GUIDE.md) first. They explain *collection*, *id*, *document* and *metadata*. This guide doesn't repeat them.

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. SMART CHUNKING ──► ✅ 3. EMBEDDING ──► ⏭️ 4. VECTOR DATABASE ──► 5. ASK QUESTIONS
                                             (embeddings_v2.jsonl)   (collection technova_v2)
```

| | Input | Output |
|---|---|---|
| **Old Step 4** | `embeddings.jsonl` (419 rows) | collection `technova_policies` |
| **New Step 4** | `embeddings_v2.jsonl` (1,460 rows) | collection `technova_v2` |

---

## 1. What is different this time?

**1. A second collection in the same database.** The old one stays, so you can compare them:

```
chroma_db/                     ◄── the same database folder as before
├── technova_policies          ◄── OLD collection: 419 chunks (we don't touch it)
└── technova_v2                ◄── NEW collection: 1,460 chunks
```

**2. More metadata.** Each chunk now has 3 new labels we can filter on:

| Label | Values | Useful for |
|---|---|---|
| `version` | `current`, `archived`, `reference` | Hiding the old 2025 rules |
| `doc_type` | `pdf`, `docx` | Searching only PDFs or only Word files |
| `section` | e.g. `4.5 Maternity Leave` | Showing the user where the answer comes from |

**3. Word files have no page number.** Their `page` is `0`, so we show the **section** instead.

---

## 2. Install

Nothing new. You installed `chromadb` in the old Step 4.

---

## 3. Build it step by step

Create a new notebook: `rag_chatbot/Step_4_Vector_Database/step4vector_v2.ipynb`.

### Step 3.1: Load the rows from Step 3

```python
import json
from pathlib import Path

INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v2.jsonl")     # the NEW file

rows = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

print("Rows loaded:", len(rows))
print("Keys:", list(rows[0].keys()))
```

**You should see:**

```
Rows loaded: 1460
Keys: ['chunk_id', 'text', 'metadata', 'embedding']
```

### Step 3.2: Open the database

```python
import chromadb

client = chromadb.PersistentClient(path="chroma_db")      # the same folder as before

for c in client.list_collections():
    print(c.name, "->", c.count())
```

**You should see** your old collection: `technova_policies -> 419`.

> Nothing printed? Then the notebook is in the wrong folder. It must be in `Step_4_Vector_Database`, next to `chroma_db`.

### Step 3.3: Create the new collection

```python
COLLECTION_NAME = "technova_v2"           # NEW name, so the old collection stays safe

existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME in existing:
    client.delete_collection(COLLECTION_NAME)       # only deletes technova_v2 from an earlier run
    print("Deleted the earlier", COLLECTION_NAME)

collection = client.create_collection(
    name=COLLECTION_NAME,
    configuration={"hnsw": {"space": "cosine"}},    # compare meanings the same way as in Step 3
)

print("Created:", collection.name)
```

**You should see:** `Created: technova_v2`.

- We delete and create again, so that running this twice doesn't mix old and new chunks.
- ⚠️ **Check the name before you run it.** If you write `technova_policies` here, your old collection is deleted.

### Step 3.4: Add all the chunks

```python
collection.add(
    ids=[row["chunk_id"] for row in rows],
    documents=[row["text"] for row in rows],
    metadatas=[row["metadata"] for row in rows],        # version, section, doc_type go in too
    embeddings=[row["embedding"] for row in rows],
)

print("Chunks in database:", collection.count())
```

**You should see:** `Chunks in database: 1460`. It takes only a few seconds.

> This is the same code as before. The new labels are already inside `row["metadata"]`, so they go in **automatically**.

### Step 3.5: Check that the labels are there

```python
for version in ["current", "archived", "reference"]:
    found = collection.get(where={"version": version})
    print(version, "->", len(found["ids"]))
```

**You should see:**

```
current -> 1078
archived -> 225
reference -> 157
```

- **`collection.get(where=...)`** returns all records with that label. It doesn't search by meaning.

---

## 4. Search the database

### Step 4.1: Make a small search function

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")       # the SAME model as Step 3!

def search(question, where=None):
    question_vector = model.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=3,
        where=where,                        # None = search everything
    )

    print("\nQ:", question)
    for meta, distance in zip(results["metadatas"][0], results["distances"][0]):
        if meta["page"] == 0:               # Word file: no page number
            place = meta["section"]
        else:                               # PDF
            place = f"{meta['section']} (page {meta['page']})"
        print(f"  {distance:.3f} | {meta['version']} | {meta['source']} | {place}")
```

Remember: Chroma gives the **distance**, so **smaller = better** (distance = 1 − similarity).

### Step 4.2: Ask a question from a Word file

```python
search("What happens to my laptop when I leave the company?")
```

**Real result:**

```
Q: What happens to my laptop when I leave the company?
  0.271 | current | Laptop_and_Asset_Policy.docx | 14.4 Exit
  0.274 | current | Laptop_and_Asset_Policy.docx | 12.2 Do not
  0.278 | current | Laptop_and_Asset_Policy.docx | 7. Return of Assets
```

✅ In the old database, this question **failed**. The best result was about holidays (0.341), because the Word files were missing. Now the right document comes first.

### Step 4.3: See the old-rules problem

```python
search("How many casual leave days do I get in a year?")
```

**Real result:**

```
Q: How many casual leave days do I get in a year?
  0.161 | current | Leave_Policy.pdf | 4.1 Casual Leave (CL) (page 11)
  0.165 | archived | Leave_Policy.pdf | B3.1 Casual Leave (CL) (page 41)
  0.213 | current | Leave_Policy.pdf | 19.1 Entitlements (page 29)
```

The first chunk says **8 days** (2026). The second says **7 days** (2025, no longer valid). If we send both to the LLM, it may mix them up.

### Step 4.4: Hide the old rules with a filter

```python
NO_OLD_RULES = {"version": {"$ne": "archived"}}

search("How many casual leave days do I get in a year?", where=NO_OLD_RULES)
```

- **`$ne`** means **"not equal"**. So this says: search only chunks whose version is **not** `archived`.

**Real result:**

```
Q: How many casual leave days do I get in a year?
  0.161 | current | Leave_Policy.pdf | 4.1 Casual Leave (CL) (page 11)
  0.213 | current | Leave_Policy.pdf | 19.1 Entitlements (page 29)
  0.223 | current | Leave_Policy.pdf | 3.3 Half-day leave (page 10)
```

✅ The old 7-day rule is gone.

> **Why not `{"version": "current"}`?** That would also hide the `reference` chunks, such as the tables that compare 2025 with 2026. Those are useful, so we remove only `archived`.

### More filters you can try

```python
search("What is the notice period for a G1 employee?", where={"doc_type": "docx"})

# two conditions together need "$and"
search("What is the notice period for a G1 employee?",
       where={"$and": [{"doc_type": "docx"}, {"version": {"$ne": "archived"}}]})
```

> ⚠️ **A wrong filter hides the right answer.** If you ask about maternity leave with `doc_type = docx`, Chroma can't see `Leave_Policy.pdf` and returns weaker results (0.264 instead of 0.148). **Use `doc_type` only for testing.** The version filter is the one to keep.

---

## 5. The complete simple file

This file only **builds** the database (steps 3.1 to 3.4). Save it as `rag_chatbot/Step_4_Vector_Database/simple_vector_db_v2.py` if you prefer a script.

```python
"""
SIMPLE VECTOR DATABASE (v2)
---------------------------
1. Load the chunks + embeddings from Step 3 (embeddings_v2.jsonl)
2. Open the ChromaDB database in the chroma_db folder
3. Create a fresh collection called technova_v2 (the old collection is not touched)
4. Add every chunk: id, text, metadata and embedding
"""
import json
from pathlib import Path

import chromadb

INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v2.jsonl")
DB_FOLDER = "chroma_db"
COLLECTION_NAME = "technova_v2"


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

    collection.add(
        ids=[row["chunk_id"] for row in rows],
        documents=[row["text"] for row in rows],
        metadatas=[row["metadata"] for row in rows],
        embeddings=[row["embedding"] for row in rows],
    )

    for c in client.list_collections():
        print(c.name, "->", c.count())


if __name__ == "__main__":
    main()
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_4_Vector_Database
..\..\ragenv\Scripts\python.exe simple_vector_db_v2.py
```

**You should see** (the order of the last 2 lines may be different):

```
Rows loaded: 1460
technova_v2 -> 1460
technova_policies -> 419
```

---

## 6. Always CHECK the database

**Restart the kernel**, then run this. It proves the data was really saved on disk:

```python
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("technova_v2")          # get = open an existing collection

print("Chunks    :", collection.count())
print("Similarity:", collection.configuration["hnsw"]["space"])

record = collection.get(ids=["Leave_Policy.pdf_s22_c0"])
print(record["metadatas"][0]["section"], "|", record["metadatas"][0]["version"])
```

**Checklist:**

- [ ] Chunks = **1460**
- [ ] Similarity = **cosine**
- [ ] The record is `4.5 Maternity Leave | current`
- [ ] The old collection `technova_policies` still has **419** chunks
- [ ] Running the build again still gives **1460**, not 2920

---

## 7. What this version does NOT handle yet

| # | Issue | In simple words | Fix later |
|---|---|---|---|
| 1 | **Questions about the old rules** | "How many casual leave days in 2025?" needs the archived chunks, but the filter hides them | Turn the filter off when the question mentions 2025 or "old policy". `retriever_v2.py` in the [Step 7 guide](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_GUIDE.md) does this |
| 2 | **Exact words** | Search by meaning can miss short lookups like "Which grade is a Vice President?" | Hybrid search (meaning + keywords), Phase G of the Step 7 guide |
| 3 | **Full rebuild each time** | One changed document means adding all chunks again | `collection.upsert` adds or updates only some chunks |
| 4 | **Excel files** | The 3 workbooks are not in the database | Ingest them in Step 1 first |

---

## 8. Next step: Step 5 (retriever)

Your retriever still uses the **old** collection. It needs 3 changes:

1. **Open the new collection:** `COLLECTION_NAME = "technova_v2"`.
2. **Hide the old rules:** add `where={"version": {"$ne": "archived"}}` to `collection.query(...)`.
3. **Show the source properly:** use the section when `page` is `0`, as in Step 4.1 above.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Collection** | A named group of records in the database, like a table. |
| **Metadata filter (`where`)** | Search only the chunks whose labels match. |
| **`$ne`** | "Not equal", e.g. version is not `archived`. |
| **`$and`** | Both conditions must be true. |
| **Distance** | How far apart two meanings are. Smaller = better. |
| **`get`** | Fetch records by ID or label, without searching by meaning. |
| **`query`** | Search by meaning: find the chunks closest to a question. |
