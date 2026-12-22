# Step 3 (v3): Embeddings for the v3 Chunks

In Step 2 (v3) you made **1,965 chunks** (`chunks_v3.jsonl`): smaller, cleaner, and with Excel.

In this step we turn each chunk into **384 numbers**, the same as in v2. The code is almost the same as v2. **One thing is new:** a short sentence we put in front of every **question** (the *question prefix*).

> New to embeddings? Read [EMBEDDINGS_GUIDE.md](EMBEDDINGS_GUIDE.md) first. For the v2 version, see [EMBEDDINGS_V2_GUIDE.md](EMBEDDINGS_V2_GUIDE.md).

---

## 0. Where are we?

```
 ✅ 1. INGESTION  ──►  ✅ 2. CHUNKING  ──►  ⏭️ 3. EMBEDDING  ──►  4. VECTOR DATABASE  ──►  5. RETRIEVER
  (+ Excel)            (chunks_v3.jsonl)     (embeddings_v3.jsonl)
```

| | Input | Output |
|---|---|---|
| v2 | `chunks_v2.jsonl` (1,460 chunks) | `embeddings_v2.jsonl` |
| **v3** | **`chunks_v3.jsonl` (1,965 chunks)** | **`embeddings_v3.jsonl`** (new) |

The v2 files are **not changed**.

---

## 1. What is different this time?

| | v2 | v3 |
|---|---|---|
| Chunks | 1,460 | **1,965** |
| File types | PDF, Word | PDF, Word, **Excel** |
| Average tokens per chunk | 128 | **109** |
| Chunks too long for the model | 6 | **0** ✅ |
| Time | about 1½ minutes | **about 1¾ minutes** |
| File size | 13.5 MB | **18 MB** |
| Model | `BAAI/bge-small-en-v1.5` | **The same** |
| **Question prefix** | No | **Yes** (new, section 4) |

**The "too long" problem is gone.** In v2, 6 table chunks had more than 512 tokens, so their last rows were cut off from the search. With 80-word chunks, the longest chunk is only 243 tokens.

---

## 2. Install

Nothing new.

---

## 3. Build it step by step

Open `rag_chatbot/Step_3_Embeddings/step3embeddings.ipynb` and add these cells at the end.

### Step 3.1: Load the v3 chunks

```python
import json
from pathlib import Path

INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v3.jsonl")      # the v3 chunks

chunks = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print("Chunks loaded:", len(chunks))
print(chunks[30]["text"][:150])
print(chunks[30]["metadata"])
```

You should see:

```
Chunks loaded: 1965
Employee Handbook | Current policy (version 4.0, effective 1 April 2026) | 4.8 Use of social media and public communication
Only authorised spokespers
{'source': 'Employee_Handbook.pdf', 'category': 'HR Policies', 'doc_type': 'pdf', 'version': 'current', 'section': '4.8 Use of social media and public communication', 'page': 12, 'chunk_index': 0}
```

> ⚠️ A different number? Go back to Step 2 (v3) and check its output first.

### Step 3.2: Count the chunks of each type

```python
from collections import Counter

print(Counter(chunk["metadata"]["doc_type"] for chunk in chunks))
print(Counter(chunk["metadata"]["version"] for chunk in chunks))
```

You should see:

```
Counter({'pdf': 1293, 'docx': 640, 'xlsx': 32})
Counter({'current': 1480, 'archived': 325, 'reference': 160})
```

`xlsx: 32` means the Excel chunks are there.

### Step 3.3: Load the model

```python
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"       # the same model as v2
model = SentenceTransformer(MODEL_NAME)

print("Max tokens the model can read:", model.max_seq_length)
```

You should see: `Max tokens the model can read: 512`.

### Step 3.4: Check that the chunks fit in the model

```python
token_counts = [len(model.tokenizer(chunk["text"])["input_ids"]) for chunk in chunks]

print("Average tokens:", round(sum(token_counts) / len(token_counts)))
print("Longest chunk :", max(token_counts))
print("Too long      :", sum(count > model.max_seq_length for count in token_counts))
```

You should see:

```
Average tokens: 109
Longest chunk : 243
Too long      : 0
```

✅ Every chunk fits completely. Nothing is cut off from the search.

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

You should see a progress bar with **62 batches** (1,965 ÷ 32), then:

```
Shape: (1965, 384)
```

⏱️ About 1¾ minutes on a laptop.

- We embed the chunk text **as it is**: header + body, **no prefix**. The prefix is for questions only (section 4).

### Step 3.6: Save to a NEW file

```python
OUTPUT_FILE = Path("output") / "embeddings_v3.jsonl"       # new name, so v2 stays safe
OUTPUT_FILE.parent.mkdir(exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk, vector in zip(chunks, vectors):
        record = {**chunk, "embedding": vector.tolist()}
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Saved:", OUTPUT_FILE, "|", len(chunks), "rows")
```

You should see: `Saved: output\embeddings_v3.jsonl | 1965 rows`. The file is about **18 MB**, so don't open it in the editor.

---

## 4. NEW: the question prefix

### What is it?

The `bge` models were trained in a special way. When you **search**, the **question** should start with this sentence:

```
Represent this sentence for searching relevant passages: 
```

So the question

```
Can I encash my sick leave?
```

is embedded as

```
Represent this sentence for searching relevant passages: Can I encash my sick leave?
```

### Why only the question, not the chunks?

A question and an answer **look different**:

| Question | Answer (chunk) |
|---|---|
| Short | Long |
| "Can I ...?" | "Sick leave is not encashable ..." |

The prefix tells the model: *"this is a **question**, find the **passages** that answer it"*. The model was trained like this: prefix on questions, nothing on passages. The model's makers recommend the same.

> ⚠️ Rule: **chunks without a prefix, questions with a prefix.** Never put the prefix on the chunks.

### Try it

```python
import numpy as np

QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "

all_vectors = np.array(vectors)


def search(question, prefix=""):
    q_vector = model.encode(prefix + question, normalize_embeddings=True)
    scores = all_vectors @ q_vector                 # compare the question with EVERY chunk
    print("\nQ:", question, "| with prefix" if prefix else "")
    shown = 0
    for i in np.argsort(-scores):                   # from the highest score to the lowest
        meta = chunks[i]["metadata"]
        if meta["version"] == "archived":
            continue                                # hide the old 2025 rules
        print(f"  {scores[i]:.3f}  {meta['source']} | {meta['section']}")
        shown += 1
        if shown == 3:
            break


search("Can I encash my sick leave?")
search("Can I encash my sick leave?", QUESTION_PREFIX)
```

You should see:

```
Q: Can I encash my sick leave?
  0.748  Leave_Policy.pdf | 17.2 Do not
  0.744  Leave_Policy.pdf | 4.2 Sick Leave (SL)
  0.732  Leave_Policy.pdf | 4.2 Sick Leave (SL)

Q: Can I encash my sick leave? | with prefix
  0.739  Leave_Policy.pdf | 19.4 Carry forward and encashment
  0.731  Leave_Policy.pdf | 19.4 Carry forward and encashment
  0.727  Leave_Policy.pdf | 6.3 Encashment on exit
```

- **Without** the prefix, the top chunk is "17.2 Do not", a list of don'ts that only *mentions* sick leave.
- **With** the prefix, the top chunks are about **encashment**, which is what the question asks.

**The scores are a little lower with the prefix. That's normal.** Only the **order** matters, not the size of the number.

### Is it really better? We measured it

On 100 test questions (`RAG_Test_Questions.jsonl`, meaning search only, 6 chunks):

| | Hit rate | MRR |
|---|---|---|
| Without prefix | 74% | 0.594 |
| **With prefix** | **77%** | **0.604** |

A small but free improvement. The v3 retriever (Step 5) uses it for every question.

---

## 5. The complete simple file

The same steps in one file. Save it as `rag_chatbot/Step_3_Embeddings/simple_embeddings_v3.py` if you prefer a script.

```python
"""
SIMPLE EMBEDDINGS (v3)
1. Load the v3 chunks (chunks_v3.jsonl)
2. Check that every chunk fits in the model
3. Turn every chunk's text into 384 numbers (no prefix on chunks!)
4. Save each chunk + its numbers to output/embeddings_v3.jsonl
"""
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v3.jsonl")
OUTPUT_FILE = Path("output") / "embeddings_v3.jsonl"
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
    vectors = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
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
..\..\ragenv\Scripts\python.exe simple_embeddings_v3.py
```

You should see:

```
Chunks loaded: 1965
Chunks too long for the model: 0
Shape: (1965, 384)
Saved: output\embeddings_v3.jsonl | 1965 rows
```

---

## 6. Always CHECK the output

### Check 1: is the file complete?

```python
with open("output/embeddings_v3.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

print("Total rows       :", len(rows))
print("All have 384     :", all(len(row["embedding"]) == 384 for row in rows))
print("All IDs unique   :", len({row["chunk_id"] for row in rows}) == len(rows))
print("Keys in one row  :", list(rows[0].keys()))
```

You should see:

```
Total rows       : 1965
All have 384     : True
All IDs unique   : True
Keys in one row  : ['chunk_id', 'text', 'metadata', 'embedding']
```

### Check 2: can the search find the Excel rules?

Use the `search` function from section 4:

```python
search("What are the holidays in Pune in 2026?", QUESTION_PREFIX)
search("What are the income tax slabs in the new regime?", QUESTION_PREFIX)
search("Is Makar Sankranti a holiday in Pune?", QUESTION_PREFIX)
```

**Real results on your data:**

```
Q: What are the holidays in Pune in 2026? | with prefix
  0.756  Holiday_and_Overtime_Policy.xlsx | Holiday Calendar
  0.750  Holiday_and_Overtime_Policy.xlsx | Holiday Calendar
  0.738  Holiday_and_Overtime_Policy.xlsx | Holiday Calendar

Q: What are the income tax slabs in the new regime? | with prefix
  0.738  Salary_Structure.xlsx | Tax Slabs
  0.734  Payroll_Guidelines.pdf | 5.5 Income tax (TDS)
  0.723  Salary_Structure.xlsx | Tax Slabs

Q: Is Makar Sankranti a holiday in Pune? | with prefix
  0.680  Leave_Policy.pdf | 19.8 Locations
  0.653  Leave_Policy.pdf | 20.18 Transfer with different holidays
  0.640  Leave_Policy.pdf | 12.2 Pune (Maharashtra)
```

What to notice:

1. ✅ **The Excel chunks work.** For general questions ("holidays in Pune", "tax slabs"), the Excel sheets come first.
2. ⚠️ **Meaning search misses exact names.** "Makar Sankranti" is a **name**, and the model doesn't know it well. The right Excel row is only at **place 4**. The same happens with *"professional tax in Karnataka"*: the Excel row is at place 12.
3. 💡 **That's why v3 adds word search (BM25) in Step 5.** Word search finds the exact words `Makar Sankranti` and `Pune` in the row. Then the re-ranker puts it on top.

**Lesson:** embeddings are great at **meaning**, but weak at **exact names and codes** (`G3`, `P1`, festival names). Don't rely on them alone.

---

## 7. What this version does NOT handle yet

| # | Issue | In simple words | Fix |
|---|---|---|---|
| 1 | **Exact names and codes** | "Makar Sankranti" is not found at place 1 | Word search + re-ranking (v3 Step 5) |
| 2 | **Everything is embedded again each time** | One changed document = re-embed all 1,965 chunks | Later: embed only new or changed chunks |
| 3 | **A bigger model** | `bge-base` may understand more, but is slower | Change `MODEL_NAME`, then **measure** |

> ⚠️ **Golden rule:** use the **same model** for the chunks and for the questions. If you change `MODEL_NAME`, run this step again for all chunks, and change it in the retriever too.

---

## 8. Next step: Step 4 (vector database)

Load `embeddings_v3.jsonl` into a **new** collection, `technova_v3`. In your Step 4 notebook, change 2 lines:

```python
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v3.jsonl")   # was embeddings_v2.jsonl
COLLECTION_NAME = "technova_v3"                                         # was technova_v2
```

Then check that `collection.count()` gives **1965**.

> 💡 The v3 guide's `build_database_v3.py` does Step 3 **and** Step 4 in one script. Use **either** that script **or** these step guides, not both. The result is the same.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Embedding / vector** | A list of numbers (here 384) that represents the meaning of a text. |
| **Token** | A word or a piece of a word. `10:50` is 3 tokens. |
| **Max tokens (512)** | The most the model can read from one text. The rest is ignored. |
| **Question prefix** | A fixed sentence put in front of the **question** only, so `bge` knows it is a search question. |
| **Batch** | A group of texts processed together (here 32), which is faster. |
| **Similarity score** | How close two meanings are. Only the **order** matters. |
| **Hit rate / MRR** | Did search find the facts? / How high was the first useful chunk? |
