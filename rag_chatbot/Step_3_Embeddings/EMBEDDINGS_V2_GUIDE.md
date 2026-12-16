# Step 3 (v2): Embeddings for the Smart Chunks

In Step 2 you made **1,460 smart chunks** from your PDFs **and** Word files (`chunks_v2.jsonl`).

In this step we turn each chunk into **384 numbers** (an *embedding*), so the computer can search by **meaning**. It's the same idea and the same free model as before. Only the input is new.

> New to embeddings? Read sections 1 and 2 of [EMBEDDINGS_GUIDE.md](EMBEDDINGS_GUIDE.md) first. This guide doesn't repeat them.

---

## 0. Where are we?

```
 ✅ 1. INGESTION  ──►  ✅ 2. SMART CHUNKING  ──►  ⏭️ 3. EMBEDDING  ──►  4. VECTOR DATABASE  ──►  5. ASK QUESTIONS
   (PDF + DOCX)         (chunks_v2.jsonl)        (embeddings_v2.jsonl)
```

| | Input | Output |
|---|---|---|
| **Old Step 3** | `chunks.jsonl` (419 chunks) | `embeddings.jsonl` |
| **New Step 3** | `chunks_v2.jsonl` (1,460 chunks) | `embeddings_v2.jsonl` |

The old files are **not changed**, so you can compare old and new.

---

## 1. What is different this time?

| | Old | New (v2) |
|---|---|---|
| Chunks | 419 | **1,460** |
| Documents | 9 PDFs | 9 PDFs + **6 Word files** |
| First line of each chunk | Just text | A **header**: document, version, section |
| Metadata | source, category, page | Also **version**, **section**, **doc_type** |
| Time | About 45 seconds | **About 1½ to 2 minutes** |
| Model | `BAAI/bge-small-en-v1.5` | **The same** |

**What exactly do we embed?** Only the `text` of each chunk, which includes the header line:

```
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 4.5 Maternity Leave     ◄ header
A woman employee who has worked for at least 80 days in the 12 months before ...              ◄ body
```

So the numbers also capture the **document name and topic**. The `metadata` is not embedded. We only keep it next to the numbers, to use later for filtering and for showing the source.

---

## 2. Install

Nothing new. You installed `sentence-transformers` in the old Step 3.

---

## 3. Build it step by step

Create a new notebook: `rag_chatbot/Step_3_Embeddings/step3embeddings_v2.ipynb`.

### Step 3.1: Load the new chunks

```python
import json
from pathlib import Path

INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v2.jsonl")      # the NEW chunks

chunks = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print("Chunks loaded:", len(chunks))
print(chunks[30]["text"][:150])
print(chunks[30]["metadata"])
```

**You should see:**

```
Chunks loaded: 1460
Employee Handbook | Current policy (version 4.0, effective 1 April 2026) | 5.2 Your responsibilities
• Perform your role to the expected standard and 
{'source': 'Employee_Handbook.pdf', 'category': 'HR Policies', 'doc_type': 'pdf', 'version': 'current', 'section': '5.2 Your responsibilities', 'page': 13, 'chunk_index': 0}
```

> ⚠️ A different number? Go back to Step 2 and check its output first. Wrong chunks give wrong embeddings.

### Step 3.2: Count the chunks of each type

A quick look, to be sure that Word files and version labels are really there:

```python
from collections import Counter

print(Counter(chunk["metadata"]["doc_type"] for chunk in chunks))
print(Counter(chunk["metadata"]["version"] for chunk in chunks))
```

**You should see:**

```
Counter({'pdf': 943, 'docx': 517})
Counter({'current': 1078, 'archived': 225, 'reference': 157})
```

- **`Counter`** counts how many times each value appears.

### Step 3.3: Load the model

```python
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"       # the same model as before
model = SentenceTransformer(MODEL_NAME)

print("Max tokens the model can read:", model.max_seq_length)
```

**You should see:** `Max tokens the model can read: 512`.

### Step 3.4: Check that the chunks fit in the model

The model reads only the first **512 tokens** of a text (a token is a word or a piece of a word). Anything after that is **ignored, with no error**. So we check:

```python
token_counts = [len(model.tokenizer(chunk["text"])["input_ids"]) for chunk in chunks]

print("Average tokens:", round(sum(token_counts) / len(token_counts)))
print("Longest chunk :", max(token_counts))

for chunk, count in zip(chunks, token_counts):
    if count > model.max_seq_length:
        print("Too long:", count, chunk["chunk_id"], "|", chunk["metadata"]["section"])
```

**You should see:**

```
Average tokens: 128
Longest chunk : 566
Too long: 539 Attendance_Policy.pdf_s42_c0 | 18.1 Prakash Vyas - May 2026
Too long: 550 Attendance_Policy.pdf_s43_c0 | 18.2 Nandini Murthy - July 2026
Too long: 539 Attendance_Policy.pdf_s44_c0 | 18.3 Hitesh Rathod - July 2026
Too long: 518 Health_Insurance_Policy.pdf_s47_c0 | 16. Claims Register 2026-27 (extract, anonymised)
Too long: 539 Bonus_Increment_Policy.docx_s53_c0 | 23. Worked Examples: Variable Pay (cycle 2026-27)
Too long: 566 Medical_Reimbursement_Policy.docx_s33_c0 | 11. Worked Examples: Claims Against the Annual Limit
```

(You may also see a warning, "Token indices sequence length is longer than...". It's about these same chunks, and you can ignore it.)

**Why are 6 chunks too long?** We limited chunks to 200 **words**, but these are tables full of times and amounts. `10:50` is 1 word but 3 tokens (`10`, `:`, `50`).

**Is it a problem? Not now:**

- It's only **6 of 1,460** chunks, and all 6 are tables of examples or records, not rules.
- Only the last 1 or 2 rows are missing **from the numbers** (the search).
- The **full text is still saved**, so Gemini will see every row when the chunk is found.

So we **continue**. (If you ever want to fix it, see section 6.)

### Step 3.5: Embed all chunks

```python
texts = [chunk["text"] for chunk in chunks]

vectors = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,      # needed for the similarity score
)

print("Shape:", vectors.shape)
```

**You should see** a progress bar with **46 batches** (1,460 ÷ 32), then:

```
Shape: (1460, 384)
```

That means 1,460 chunks with 384 numbers each. ⏱️ It took **about 1½ minutes** on your laptop.

### Step 3.6: Save to a NEW file

```python
OUTPUT_FILE = Path("output") / "embeddings_v2.jsonl"       # new name, so the old file stays safe
OUTPUT_FILE.parent.mkdir(exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk, vector in zip(chunks, vectors):
        record = {**chunk, "embedding": vector.tolist()}
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Saved:", OUTPUT_FILE, "|", len(chunks), "rows")
```

- **`{**chunk, "embedding": ...}`** makes a **copy** of the chunk and adds the numbers to it.
- **`.tolist()`** turns the numbers into a normal Python list, because `json` can't save the model's own format.

**You should see:** `Saved: output\embeddings_v2.jsonl | 1460 rows`. The file is about **13.5 MB**, so don't open it in the editor (it will be slow).

---

## 4. The complete simple file

The same steps in one file. Save it as `rag_chatbot/Step_3_Embeddings/simple_embeddings_v2.py` if you prefer a script.

```python
"""
SIMPLE EMBEDDINGS (v2)
----------------------
1. Load the smart chunks from Step 2 (chunks_v2.jsonl)
2. Warn about chunks that are too long for the model
3. Turn every chunk's text into 384 numbers
4. Save each chunk + its numbers to output/embeddings_v2.jsonl
"""
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v2.jsonl")
OUTPUT_FILE = Path("output") / "embeddings_v2.jsonl"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def count_too_long(model, chunks):
    too_long = 0
    for chunk in chunks:
        tokens = len(model.tokenizer(chunk["text"])["input_ids"])
        if tokens > model.max_seq_length:
            too_long += 1
    return too_long


def main():
    chunks = load_chunks(INPUT_FILE)
    print("Chunks loaded:", len(chunks))

    model = SentenceTransformer(MODEL_NAME)
    print("Chunks too long for the model:", count_too_long(model, chunks))

    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print("Shape:", vectors.shape)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk, vector in zip(chunks, vectors):
            record = {**chunk, "embedding": vector.tolist()}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("Saved:", OUTPUT_FILE, "|", len(chunks), "rows")


if __name__ == "__main__":
    main()
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_3_Embeddings
..\..\ragenv\Scripts\python.exe simple_embeddings_v2.py
```

**You should see:**

```
Chunks loaded: 1460
Chunks too long for the model: 6
Shape: (1460, 384)
Saved: output\embeddings_v2.jsonl | 1460 rows
```

---

## 5. Always CHECK the output

### Check 1: is the file complete?

```python
with open("output/embeddings_v2.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

print("Total rows       :", len(rows))
print("All have 384     :", all(len(row["embedding"]) == 384 for row in rows))
print("All IDs unique   :", len({row["chunk_id"] for row in rows}) == len(rows))
print("Keys in one row  :", list(rows[0].keys()))
```

**Checklist:**

- [ ] Total rows = **1460**
- [ ] All have 384 = **True**
- [ ] All IDs unique = **True** (the database in Step 4 needs this)
- [ ] Keys = `chunk_id`, `text`, `metadata`, `embedding`

### Check 2: does the search work?

```python
import numpy as np

all_vectors = np.array([row["embedding"] for row in rows])

def search(question, hide_old=False):
    q_vector = model.encode(question, normalize_embeddings=True)
    scores = all_vectors @ q_vector                 # compare the question with EVERY chunk
    print("\nQ:", question)
    shown = 0
    for i in np.argsort(-scores):                   # from the highest score to the lowest
        meta = rows[i]["metadata"]
        if hide_old and meta["version"] == "archived":
            continue                                # skip the old 2025 rules
        print(f"  {scores[i]:.3f}  {meta['source']} | {meta['version']} | {meta['section']}")
        shown += 1
        if shown == 3:
            break

search("How many days a week can I work from home?")
search("How many weeks of maternity leave do I get?")
search("How many weeks of maternity leave do I get?", hide_old=True)
```

**Real results on your data:**

```
Q: How many days a week can I work from home?
  0.806  Work_From_Home_Policy.docx | current | 19.1 Hybrid model
  0.791  Work_From_Home_Policy.docx | archived | B2.1 Weekly pattern
  0.791  Work_From_Home_Policy.docx | current | 3.4 Unused WFH days

Q: How many weeks of maternity leave do I get?
  0.858  Leave_Policy.pdf | archived | B3.5 Maternity Leave
  0.852  Leave_Policy.pdf | current | 4.5 Maternity Leave
  0.828  Leave_Policy.pdf | current | 19.5 Family leave

Q: How many weeks of maternity leave do I get?
  0.852  Leave_Policy.pdf | current | 4.5 Maternity Leave
  0.828  Leave_Policy.pdf | current | 19.5 Family leave
  0.828  Leave_Policy.pdf | current | 18.7 Apply for maternity leave
```

Three things to notice:

1. ✅ **Word files work.** The right answer now comes from `Work_From_Home_Policy.docx`. The old embeddings had no Word files, so the best they could find was the attendance policy, with a score of 0.683.
2. ⚠️ **The old rule can still come first** (0.858 against 0.852). The two sections have almost the same text, so embeddings **can't** reliably tell old from new. The header alone is not enough.
3. ✅ **The `version` label fixes it.** With `hide_old=True`, the current rule is at the top. You will do the same thing in the database in Steps 4 and 5.

---

## 6. What this version does NOT handle yet

| # | Issue | In simple words | Fix later |
|---|---|---|---|
| 1 | **6 chunks are too long** | Their last rows are not part of the search | Set `MAX_WORDS = 160` in Step 2 and run Steps 2 and 3 again. I tested the chunking: 0 chunks are too long, and the total becomes 1,528. |
| 2 | **Old rules are still in the results** | We only hid them in our small test | Version filter in the retriever (Phase E of the [Step 7 guide](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_GUIDE.md)) |
| 3 | **Everything is embedded again each time** | One changed document means re-embedding all 1,460 chunks | Embed only the new or changed chunks |
| 4 | **A bigger model** | `bge-base` may give better results but is slower | Change `MODEL_NAME`, then **measure** with Step 7 |

> ⚠️ **Golden rule:** use the **same model** for the chunks and for the user's questions. If you change `MODEL_NAME`, run this step again for all chunks, and change it in the retriever too.

---

## 7. Next step: Step 4 (vector database)

In your Step 4 notebook, change 2 lines:

```python
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v2.jsonl")   # was embeddings.jsonl
COLLECTION_NAME = "technova_v2"                                         # was technova_policies
```

Then check that `collection.count()` gives **1460**. The new collection name keeps your old database collection safe.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Embedding / vector** | A list of numbers (here 384) that represents the meaning of a text. |
| **Token** | A word or a piece of a word. Numbers and symbols often become several tokens. |
| **Max tokens (512)** | The most the model can read from one text. The rest is ignored. |
| **Batch** | A group of texts processed together (here 32), which is faster. |
| **Similarity score** | How close two meanings are. Higher = more similar. |
| **Metadata filter** | Keeping or skipping chunks by their labels, e.g. skip `version = archived`. |
