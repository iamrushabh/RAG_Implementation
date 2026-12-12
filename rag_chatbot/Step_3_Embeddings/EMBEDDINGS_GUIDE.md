# Step 3: Embeddings, a Beginner Guide

In Step 2 we cut the pages into **419 chunks** (`Step_2_Chunking/output/chunks.jsonl`).

In this step we turn every chunk into a **list of numbers** (an *embedding*), so the computer can search by **meaning** instead of by exact words. We use a **free model that runs on your own laptop**: no API key, no cost, and no data leaves your computer.

---

## 0. Where are we?

```
 ✅ 1. INGESTION  ──►  ✅ 2. CHUNKING  ──►  ⏭️ 3. EMBEDDING  ──►  4. VECTOR DATABASE  ──►  5. ASK QUESTIONS
    (pages.jsonl)       (chunks.jsonl)       (embeddings.jsonl)
```

| | Input | Output |
|---|---|---|
| **Step 3** | `Step_2_Chunking/output/chunks.jsonl` (419 chunks) | `Step_3_Embeddings/output/embeddings.jsonl` |

---

## 1. What is an embedding? (no maths needed)

### The problem with normal word search

A user asks: **"How many days of earned leave do I get in a year?"**

The policy says: **"Employees accrue 1.5 days of EL every month, 18 days per year."**

A normal word search (like `Ctrl + F`) looks for the **same words**. The question says "earned leave", but the policy says "EL" and "accrue", so the search may **miss** the answer, even though the meaning is the same.

### The idea: turn meaning into numbers

An **embedding model** reads a text and gives back a list of numbers (here: **384 numbers**). Think of it as an **address for the meaning** of the text, like GPS coordinates:

```
"How many days of earned leave do I get?"   ──►  [-0.014, 0.087, 0.037, -0.027, ... 384 numbers]
"Employees accrue 1.5 days of EL per month" ──►  [-0.021, 0.079, 0.041, -0.019, ... 384 numbers]
"Return the laptop on your last day"        ──►  [ 0.052, -0.033, 0.008, 0.061, ... 384 numbers]
```

> **Key idea:** texts with **similar meaning** get **similar numbers**, so they are "close together".
> Texts about different things are "far apart". The words don't need to match, only the meaning.

### A real test on your laptop

I ran the model on these sentences. The **similarity score** goes from 0 (unrelated) to 1 (same meaning):

| Question | Compared with | Score |
|---|---|---|
| "How many days of earned leave do I get in a year?" | "Employees accrue 1.5 days of EL every month, 18 days per year." | **0.673** ✅ closer |
| "How many days of earned leave do I get in a year?" | "The laptop must be returned to IT on the last working day." | **0.509** ❌ further |

The leave sentence scores higher, even though it uses different words ("EL", "accrue"). **That is the whole point of embeddings.**

---

## 2. Which model do we use, and why?

We use **`BAAI/bge-small-en-v1.5`**, a free model from Hugging Face (a big online library of AI models).

| Property | Value | Why it's good for us |
|---|---|---|
| Cost | Free | No API key, no bill |
| Runs on | Your laptop's CPU | No GPU or internet needed after the first download |
| Download size | About 130 MB, **only once** | Saved on your computer (in a cache) after the first run |
| Numbers per text | **384** | Small and fast |
| Max input | **512 tokens** | Our longest chunk is 451 tokens, so **every chunk fits fully** ✅ |
| Time for all 419 chunks | **About 45 seconds** (measured on your laptop) | Fast enough |

> **Why not the popular `all-MiniLM-L6-v2`?** It only reads the first **256 tokens**. Our average chunk is 226 tokens, but many are longer, so their ends would be **silently cut off**. `bge-small` reads up to 512.

> **Reminder: what is a token?** A word or a piece of a word. Our 200-word chunks are about 226 tokens on average.

---

## 3. Install the library

We use **`sentence-transformers`**, the most common Python library for embedding models.

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install sentence-transformers
```

> ✅ I have **already installed it** in `ragenv` for you and added it to `requirements.txt`.
> It is a big install (several minutes), because it includes **PyTorch**, the engine that runs AI models.

**Restart your notebook kernel** after installing, so the notebook can see the new library.

### A warning you can ignore

The first time you load the model, you may see a long yellow warning like:

```
UserWarning: `huggingface_hub` cache-system uses symlinks by default ... your machine does not support them ...
```

This is **harmless** on Windows. The model still downloads and works. It only means the saved files take slightly more disk space.

---

## 4. Build it step by step

Create a new folder and notebook: `rag_chatbot/Step_3_Embeddings/step3embeddings.ipynb`. Run each step and look at the output.

### Step 4.1: Load the model and embed ONE sentence

```python
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

model = SentenceTransformer(MODEL_NAME)     # first time: downloads about 130 MB, then uses the saved copy

vector = model.encode("How many days of earned leave do I get?")

print("How many numbers?", len(vector))
print("First 5 numbers:", vector[:5])
```

**You should see:** `How many numbers? 384` and 5 small decimal numbers.

> The individual numbers mean nothing to a human. **Don't try to read them.** Only the **comparison** between two lists of numbers is useful.

### Step 4.2: Compare sentences (see the magic)

```python
sentences = [
    "How many days of earned leave do I get in a year?",              # question
    "Employees accrue 1.5 days of EL every month, 18 days per year.", # related answer
    "The laptop must be returned to IT on the last working day.",     # unrelated
]

vectors = model.encode(sentences, normalize_embeddings=True)

print("Question vs leave sentence :", vectors[0] @ vectors[1])
print("Question vs laptop sentence:", vectors[0] @ vectors[2])
```

**You should see** about `0.67` for the leave sentence and `0.51` for the laptop sentence. **Higher = more similar.**

Two new things here:
- **`normalize_embeddings=True`** makes every list of numbers the same "length" (1). After that, comparing two texts is just simple multiplication.
- **`@`** is Python's symbol for multiplying two lists of numbers position by position and adding up the results (called a *dot product*). For normalized vectors, the result is the **similarity score**, also called **cosine similarity**.

> 🧪 **Try it yourself:** write your own 3 sentences, two about the same topic in different words and one unrelated, and check the scores.

### Step 4.3: Load the chunks from Step 2

```python
import json
from pathlib import Path

# The notebook is in rag_chatbot/Step_3_Embeddings, so "../" goes up to rag_chatbot
INPUT_FILE = Path("../Step_2_Chunking/output/chunks.jsonl")

print("Looking for:", INPUT_FILE.resolve())
print("File exists?", INPUT_FILE.exists())

chunks = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print("Chunks loaded:", len(chunks))
```

**You should see:** `File exists? True` and `Chunks loaded: 419`.

### Step 4.4: Embed ALL chunks at once

```python
texts = [chunk["text"] for chunk in chunks]     # take only the text of each chunk

vectors = model.encode(
    texts,
    batch_size=32,                # process 32 chunks at a time (faster than one by one)
    show_progress_bar=True,       # shows a progress bar so you know it's working
    normalize_embeddings=True,    # same as in Step 4.2: needed for the similarity score
)

print("Shape:", vectors.shape)
```

- `[chunk["text"] for chunk in chunks]` is a **list comprehension**: a short way to make a new list. It means "for every chunk, take its text".
- **`batch_size=32`**: the model works on 32 texts at the same time instead of 1, which is much faster.

**You should see** a progress bar, then `Shape: (419, 384)`. That means **419 rows** (one per chunk), each with **384 numbers**.

> ⏱️ This takes **about 45 seconds** on your laptop. Wait for the progress bar to finish.

### Step 4.5: Save the chunks together with their embeddings

We add the numbers to each chunk record and save everything to a new file:

```python
OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)
OUTPUT_FILE = OUTPUT_FOLDER / "embeddings.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()       # add the 384 numbers to the record
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Saved to:", OUTPUT_FILE.resolve())
```

- **`zip(chunks, vectors)`** walks through **two lists side by side**: chunk 1 with vector 1, chunk 2 with vector 2, and so on. This works because `model.encode` returns the vectors **in the same order** as the texts we gave it.
- **`.tolist()`** converts the model's number format (a *NumPy array*) into a normal Python list, because `json` can't save NumPy arrays directly.

Each line in the file now looks like this:

```json
{
  "chunk_id": "Leave_Policy.pdf_p12_c0",
  "text": "4.3 Earned Leave (EL) Earned leave accrues at 1.5 days ...",
  "metadata": {"source": "Leave_Policy.pdf", "category": "HR Policies", "page": 12, "chunk_index": 0},
  "embedding": [-0.0144, 0.0873, 0.0373, ... 384 numbers ...]
}
```

> The file is about **4 MB**. It's big because of the numbers. That's normal, and it's why opening it in the editor can be slow.

---

## 5. The complete simple file

You can use it as a notebook (one step per cell) or save it as `rag_chatbot/Step_3_Embeddings/simple_embeddings.py`.

```python
"""
SIMPLE EMBEDDINGS
-----------------
1. Load the chunks made in Step 2 (chunks.jsonl)
2. Load a free local embedding model (BAAI/bge-small-en-v1.5)
3. Turn every chunk's text into 384 numbers (its "meaning address")
4. Save each chunk + its numbers to output/embeddings.jsonl
"""
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
INPUT_FILE = Path("../Step_2_Chunking/output/chunks.jsonl")    # made in Step 2
OUTPUT_FOLDER = Path("output")
OUTPUT_FILE = OUTPUT_FOLDER / "embeddings.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # free, runs on your laptop, 384 numbers per text


# ---------------------------------------------------------------
# Step A: load the chunks from Step 2
# ---------------------------------------------------------------
def load_chunks(path):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


# ---------------------------------------------------------------
# Step B: run everything and save
# ---------------------------------------------------------------
def main():
    chunks = load_chunks(INPUT_FILE)
    print(f"Chunks loaded: {len(chunks)}")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print(f"Shape: {vectors.shape}")      # (number of chunks, 384)

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector.tolist()
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
```

### How to run it (as a script)

```bash
cd rag_chatbot\Step_3_Embeddings
..\..\ragenv\Scripts\python.exe simple_embeddings.py
```

### What you should see

I ran this code on your `chunks.jsonl`, and this is the real result:

```
Chunks loaded: 419
Loading model: BAAI/bge-small-en-v1.5
Batches: 100%|██████████| 14/14
Shape: (419, 384)
Saved to: ...\Step_3_Embeddings\output\embeddings.jsonl
```

(14 batches, because 419 chunks ÷ 32 per batch = 14 batches.)

---

## 6. Always CHECK the output

```python
import json

with open("output/embeddings.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

print("Total rows:", len(rows))
print("Numbers per row:", len(rows[0]["embedding"]))
print("Keys in one row:", list(rows[0].keys()))
```

**Checklist:**

- [ ] Total rows = **419** (the same as the number of chunks)
- [ ] Numbers per row = **384** for **every** row
- [ ] Each row still has `chunk_id`, `text` and `metadata`, plus the new `embedding`

### Bonus: a sneak preview of search (Step 5)

You can already **search by meaning**. This is the core of the chatbot:

```python
import numpy as np

all_vectors = np.array([row["embedding"] for row in rows])     # 419 x 384 table of numbers

question = "How many weeks of maternity leave do I get?"
q_vector = model.encode(question, normalize_embeddings=True)

scores = all_vectors @ q_vector            # similarity of the question with EVERY chunk
best = np.argsort(-scores)[:3]             # positions of the 3 highest scores

for i in best:
    print(round(float(scores[i]), 3), rows[i]["chunk_id"])
    print("   ", rows[i]["text"][:120])
```

**Real results on your data:**

```
Q: How many weeks of maternity leave do I get?
  0.836  Leave_Policy.pdf_p41_c2   "...worked for at least 80 days in the 12 months before ... delivery ..."   ⚠️
  0.826  Leave_Policy.pdf_p12_c1   "...entitled to 26 weeks of paid maternity leave..."                         ✅
  0.798  Leave_Policy.pdf_p40_c2   "...Commissioning Mother Leave 12 weeks..."                                  ⚠️

Q: What is the notice period when I resign?
  0.804  Resignation_Policy.pdf_p13_c0   "B1. Purpose and Scope Version 3.0 applies to ..."         ⚠️
  0.792  Resignation_Policy.pdf_p6_c1    "...HR accepts on day 5. 5. Withdrawal ..."
  0.791  Resignation_Policy.pdf_p6_c0    "1. Quick Reference Card ... (v4.0, effective 1 April 2026)"
```

Two things to notice:
1. ✅ **It works.** The search finds the right PDF and the right topic, without any exact word matching.
2. ⚠️ **The old-rules problem is real.** For **both** questions, the **top** result is from **Part B, the old version 3.0**: pages 40 to 41 of the leave policy (Part B starts at page 38), and page 13 of the resignation policy (Part B is pages 12 to 14). Only page 12 of the leave policy is the current 2026 rule. The search can't tell old rules from new ones, because we never labelled them. This is the **"Old vs new rules"** item on our improvement list, and now you have **seen** why it matters.

---

## 7. What this simple version does NOT handle yet

| # | Improvement | In simple words |
|---|---|---|
| 1 | **A vector database** (Step 4, next) | Right now the numbers sit in a JSON file, and we compare the question with all 419 chunks one by one. A vector database stores them properly and searches fast, even with millions of chunks. |
| 2 | **Question prefix for bge models** | `bge` models can work slightly better if questions start with `"Represent this sentence for searching relevant passages: "`. It's optional, and we'll test it in Step 5. |
| 3 | **Bigger or better models** | For example `bge-base` (768 numbers) or a paid API model. These give better quality but are slower or cost money. Easy to swap later: change `MODEL_NAME`, then re-run this step. |
| 4 | **Old vs new rule labels** | Fix this in ingestion (Step 1), so the search can prefer the 2026 rules. |

> ⚠️ **Important rule for later:** the **same model** must be used for the chunks (now) **and** for the user's questions (Step 5). Numbers from two different models can't be compared, just like GPS coordinates and postal codes. If you ever change `MODEL_NAME`, re-run this step for all chunks.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Embedding** | A list of numbers (here 384) that represents the **meaning** of a text. |
| **Embedding model** | The AI model that turns text into an embedding. Ours: `BAAI/bge-small-en-v1.5`. |
| **Vector** | Another name for a list of numbers. "Embedding" and "vector" are often used to mean the same thing. |
| **Dimension** | How many numbers are in each vector (here: 384). |
| **Similarity score / cosine similarity** | How close two meanings are. Higher = more similar. |
| **Normalize** | Making every vector the same length, so the similarity is a simple multiplication (`@`). |
| **Batch** | A group of texts processed together (here 32), which is faster. |
| **Hugging Face** | A website and library where free AI models are shared. Our model is downloaded from there once. |
| **PyTorch** | The engine that runs AI models. It was installed together with `sentence-transformers`. |
| **NumPy** | A Python library for working with lots of numbers quickly. |
