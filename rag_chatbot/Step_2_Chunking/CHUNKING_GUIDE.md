# Step 2: Chunking, a Beginner Guide

In Step 1 (ingestion) we turned 9 PDFs into **230 clean pages** in `Step_1/output/pages.jsonl`.

In this step we cut those pages into **smaller pieces called chunks**. As before, we start with the **simplest version that works**, and we will improve it later.

---

## 0. Where are we?

```
 ✅ 1. INGESTION  ──►  ⏭️ 2. CHUNKING  ──►  3. EMBEDDING  ──►  4. VECTOR DATABASE  ──►  5. ASK QUESTIONS
    (pages.jsonl)       (chunks.jsonl)
```

| | Input | Output |
|---|---|---|
| **Step 2** | `Step_1/output/pages.jsonl` (230 pages) | `Step_2_Chunking/output/chunks.jsonl` |

Chunking does **not** read PDFs again. It only reads the file we made in Step 1. Each step reads the output of the step before it.

---

## 1. Why do we need chunking at all?

Imagine a user asks: **"How many weeks of maternity leave do I get?"**

Page 12 of `Leave_Policy.pdf` covers **4 different topics**: Earned Leave, Intern Leave, Maternity Leave and Adoption Leave.

**If we search whole pages:**
The chatbot finds page 12, but the page talks about 4 things. The answer is "buried" and the search match is weaker, because the meaning of the page is a **mix** of 4 topics.

**If we search smaller chunks:**
The chatbot finds a piece that is **mostly about maternity leave**. That gives a stronger match, a more focused answer, and less text sent to the LLM.

> **Simple rule:** smaller pieces mean **more precise search**. But pieces that are too small lose their **context** (meaning).
> Chunking is about finding a good middle size.

There is one more reason. In Step 3, an **embedding model** turns each piece into numbers, and these models have a maximum input length. Small chunks always fit.

---

## 2. Two settings you must understand: chunk size and overlap

### Chunk size = how big each piece is

We measure it in **words**, because words are easy to count and understand.

> **Our data:** an average page has about **250 words**, and the longest has 494.
> We choose **`CHUNK_SIZE = 200` words**, so most pages become **1 to 3 chunks**.

### Overlap = how many words two neighbouring chunks share

Without overlap, a sentence can be **cut in half** between two chunks, and neither chunk has the full meaning:

```
Chunk 1: "... From the third child onwards the entitlement is 12 weeks. Maternity leave is paid"
Chunk 2: "at full gross salary ..."
                    ▲
        "is paid ... at full gross salary" is split, so neither chunk has the full rule ❌
```

**With overlap**, the end of chunk 1 is **repeated** at the start of chunk 2, so the sentence is complete in at least one chunk:

```
Words:   1 ─────────────────────────── 200
Chunk 1: [██████████████████████████████]
Chunk 2:                       [██████████████████████████████]
                               161 ──── 200 ─────────────── 360
                               └ 40 shared words ┘
```

> We choose **`OVERLAP = 40` words**, which is 20% of the chunk size. Between 10% and 20% is a common starting point.

### A tiny example you can check by hand

The text has 10 words, with `chunk_size = 4` and `overlap = 1`:

```
w1 w2 w3 w4 w5 w6 w7 w8 w9 w10

Chunk 1: w1 w2 w3 w4
Chunk 2:          w4 w5 w6 w7         ← starts 1 word back (overlap = 1)
Chunk 3:                   w7 w8 w9 w10
```

Each new chunk starts `chunk_size - overlap` words later (4 - 1 = 3 words later).

---

## 3. Decide what the OUTPUT should look like

One record per chunk:

```json
{
  "chunk_id": "Leave_Policy.pdf_p12_c0",
  "text": "4.3 Earned Leave (EL) Earned leave accrues at 1.5 days for every completed month ...",
  "metadata": {
    "source": "Leave_Policy.pdf",
    "category": "HR Policies",
    "page": 12,
    "chunk_index": 0
  }
}
```

- **`chunk_id`**: a **unique name** for every chunk (file + page + chunk number). The vector database in Step 4 needs a unique ID for each item.
- **`metadata`**: copied from the page, so every chunk still knows **where it came from**. We add `chunk_index`, which is 0, 1, 2… inside the page.

---

## 4. Build it step by step

Create a new notebook in `rag_chatbot/Step_2_Chunking/`. Run each step and **look at the output** before moving on.

### Step 4.1: Load the pages from Step 1

```python
import json
from pathlib import Path

# The notebook is in rag_chatbot/Step_2_Chunking, so "../" goes up to rag_chatbot
INPUT_FILE = Path("../Step_1/output/pages.jsonl")

print("Looking for:", INPUT_FILE.resolve())
print("File exists?", INPUT_FILE.exists())

pages = []
with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:                       # one line = one page
        pages.append(json.loads(line))   # text -> Python dictionary

print("Pages loaded:", len(pages))
print(pages[0]["metadata"])
```

**You should see:** `File exists? True` and `Pages loaded: 230`.

> If you see `False`, the path is wrong. Remember the lesson from Step 1: a relative path starts from **where the notebook is**.

### Step 4.2: Split a text into words

```python
text = pages[10]["text"]

words = text.split()          # split on spaces AND newlines

print("Number of words:", len(words))
print(words[:15])
```

- `.split()` with nothing inside the brackets splits on **any** whitespace: spaces, newlines and tabs.
- **Bonus:** when we later glue the words back with `" ".join(...)`, the broken PDF lines from Step 1 become normal sentences. 🎉

### Step 4.3: The chunking function

This is the heart of this step. Read it slowly.

```python
def split_into_chunks(text, chunk_size, overlap):
    words = text.split()
    chunks = []
    start = 0                                    # where the current chunk begins

    while True:
        end = start + chunk_size                 # where the current chunk ends
        chunk_words = words[start:end]           # take the words from start to end
        chunks.append(" ".join(chunk_words))     # glue them back into one string

        if end >= len(words):                    # reached the end of the text? stop
            break

        start = start + chunk_size - overlap     # move forward, but step back by "overlap"

    return chunks
```

**Test it with the tiny example from section 2:**

```python
print(split_into_chunks("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", chunk_size=4, overlap=1))
```

**You should see:**

```
['w1 w2 w3 w4', 'w4 w5 w6 w7', 'w7 w8 w9 w10']
```

> Don't continue until this output makes sense to you. Everything else in this step builds on it.

> **Note:** `words[start:end]` never crashes, even if `end` is bigger than the list. Python just gives you whatever words are left.

### Step 4.4: Try it on one real page

```python
pieces = split_into_chunks(pages[10]["text"], chunk_size=200, overlap=40)

print("This page became", len(pieces), "chunks")
for p in pieces:
    print(len(p.split()), "words:", p[:80], "...")
```

Check that the **last 40 words** of chunk 1 are the **first 40 words** of chunk 2. That is the overlap.

### Step 4.5: Turn one page into chunk records (with metadata)

```python
CHUNK_SIZE = 200     # words per chunk
OVERLAP = 40         # words shared between neighbouring chunks
MIN_WORDS = 15       # throw away chunks smaller than this


def chunk_page(page):
    records = []
    meta = page["metadata"]
    pieces = split_into_chunks(page["text"], CHUNK_SIZE, OVERLAP)

    for i, piece in enumerate(pieces):           # i = 0, 1, 2, ...
        if len(piece.split()) < MIN_WORDS:
            continue                             # too small to be useful

        record = {
            "chunk_id": f"{meta['source']}_p{meta['page']}_c{i}",
            "text": piece,
            "metadata": {
                "source": meta["source"],
                "category": meta["category"],
                "page": meta["page"],
                "chunk_index": i,
            },
        }
        records.append(record)

    return records
```

- `enumerate(pieces)` gives you **both** the number (`i`) and the item (`piece`).
- **Why `MIN_WORDS`?** Some PDF pages contain only a divider title like `"Part C - Reference"` (4 words). A chunk like that can't answer any question, so we skip it.

### Step 4.6: Chunk ALL pages and save

```python
all_chunks = []
for page in pages:
    all_chunks.extend(chunk_page(page))

OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)               # create the folder (lesson from Step 1!)
OUTPUT_FILE = OUTPUT_FOLDER / "chunks.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Chunks created:", len(all_chunks))
print("Saved to:", OUTPUT_FILE.resolve())
```

---

## 5. The complete simple file

Here are all the steps together. You can use it as a notebook (one function per cell) or save it as `rag_chatbot/Step_2_Chunking/simple_chunking.py`.

```python
"""
SIMPLE CHUNKING
---------------
1. Load the pages made in Step 1 (pages.jsonl)
2. Cut every page into chunks of 200 words, with 40 words of overlap
3. Skip tiny chunks (divider pages like "Part C - Reference")
4. Give every chunk a unique id + the page's metadata
5. Save everything to output/chunks.jsonl
"""
import json
from pathlib import Path


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
INPUT_FILE = Path("../Step_1/output/pages.jsonl")    # made in Step 1
OUTPUT_FOLDER = Path("output")
OUTPUT_FILE = OUTPUT_FOLDER / "chunks.jsonl"

CHUNK_SIZE = 200     # words per chunk
OVERLAP = 40         # words shared between neighbouring chunks
MIN_WORDS = 15       # skip chunks smaller than this


# ---------------------------------------------------------------
# Step A: load the pages from Step 1
# ---------------------------------------------------------------
def load_pages(path):
    pages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            pages.append(json.loads(line))
    return pages


# ---------------------------------------------------------------
# Step B: cut one text into overlapping word chunks
# ---------------------------------------------------------------
def split_into_chunks(text, chunk_size, overlap):
    words = text.split()
    chunks = []
    start = 0
    while True:
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start = start + chunk_size - overlap
    return chunks


# ---------------------------------------------------------------
# Step C: one page -> list of chunk records (with metadata)
# ---------------------------------------------------------------
def chunk_page(page):
    records = []
    meta = page["metadata"]
    pieces = split_into_chunks(page["text"], CHUNK_SIZE, OVERLAP)

    for i, piece in enumerate(pieces):
        if len(piece.split()) < MIN_WORDS:
            continue

        record = {
            "chunk_id": f"{meta['source']}_p{meta['page']}_c{i}",
            "text": piece,
            "metadata": {
                "source": meta["source"],
                "category": meta["category"],
                "page": meta["page"],
                "chunk_index": i,
            },
        }
        records.append(record)
    return records


# ---------------------------------------------------------------
# Step D: run everything and save
# ---------------------------------------------------------------
def main():
    pages = load_pages(INPUT_FILE)
    print(f"Pages loaded: {len(pages)}")

    all_chunks = []
    for page in pages:
        all_chunks.extend(chunk_page(page))

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Chunks created: {len(all_chunks)}")
    print(f"Saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
```

### How to run it (as a script)

```bash
cd rag_chatbot\Step_2_Chunking
..\..\ragenv\Scripts\python.exe simple_chunking.py
```

### What you should see

I ran this code on your `pages.jsonl`, and this is the real result:

```
Pages loaded: 230
Chunks created: 419
```

| Fact | Value |
|---|---|
| Pages in | 230 |
| Chunks out | **419** |
| Pages that became 1 / 2 / 3 chunks | 53 / 111 / 48 |
| Pages skipped (divider pages under 15 words) | 18 |
| Smallest / average / biggest chunk | 33 / 157 / 200 words |
| Every `chunk_id` unique? | ✅ Yes |

---

## 6. Always CHECK the output

```python
import json, collections

with open("output/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

print("Total chunks:", len(chunks))

# How many chunks per PDF?
print(collections.Counter(c["metadata"]["source"] for c in chunks))

# Look at two neighbouring chunks and find the overlap
for c in chunks:
    if c["metadata"]["source"] == "Leave_Policy.pdf" and c["metadata"]["page"] == 12:
        print(c["chunk_id"])
        print("  START:", c["text"][:120])
        print("  END:  ", c["text"][-120:])
```

**Checklist:**

- [ ] Total chunks = 419
- [ ] All 9 PDFs appear in the count
- [ ] The **END** of `..._c0` and the **START** of `..._c1` share the same words (the overlap)
- [ ] No chunk is just "Part C - Reference"
- [ ] Every chunk still has `source`, `category` and `page`

**Real example (Leave_Policy.pdf, page 12):** look at the words in bold, which appear in both chunks.

```
..._c0  END:   "... From the third child onwards the entitlement is 12 weeks. Maternity leave is paid"
..._c1  START: "before the expected date of delivery is entitled to 26 weeks of paid maternity leave,
                of which up to 8 weeks may be taken before delivery. From the third child onwards
                the entitlement is 12 weeks. Maternity leave is paid at full gross salary ..."
```

Chunk 1 cut the sentence at *"Maternity leave is paid"*, but chunk 2 repeats it and **completes it** (*"... at full gross salary"*). This is exactly what overlap is for. ✅

---

## 7. Play with the settings (recommended!)

Change the settings, run again, and watch what happens:

| Try | What you will notice |
|---|---|
| `CHUNK_SIZE = 50` | Many more chunks. Each one is very small and often lacks context. |
| `CHUNK_SIZE = 500` | Fewer chunks, about one per page. Back to the "mixed topics" problem. |
| `OVERLAP = 0` | Sentences get cut between chunks, with no repeat. |
| `OVERLAP = 150` | Lots of repeated text and many near-duplicate chunks. |

There is no single "perfect" number. **200 words / 40 overlap** is a sensible start. Once the chatbot works (Step 5), we can test which size gives the best answers.

---

## 8. What this simple version does NOT handle yet

This is on purpose, and we will come back to it:

| # | Improvement | In simple words |
|---|---|---|
| 1 | **Cut at sentence ends** | We cut after exactly 200 words, even in the middle of a sentence. A smarter splitter cuts at a `.` or a paragraph break. |
| 2 | **Split by headings** | A chunk can contain the end of "4.5 Maternity Leave" and the start of "4.6 Adoption Leave". Splitting at headings keeps one topic per chunk. |
| 3 | **Count tokens, not words** | Embedding models count **tokens** (word pieces), not words. Roughly, 200 words ≈ 260 tokens. Counting tokens is more exact. |
| 4 | **Chunks that cross pages** | We chunk each page on its own, so a rule that continues on the next page is split. (The good side: the page number is always exact.) |
| 5 | **Add a title to each chunk** | Put `"Leave Policy, page 12:"` at the start of every chunk, so the chunk text says what it's about. |

Your old `chunking.py` already uses tokens (number 3), which is why it looked more complicated.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Chunk** | A small piece of text. It is the unit that gets searched. |
| **Chunk size** | How long each piece is (here: 200 words). |
| **Overlap** | How many words two neighbouring chunks share (here: 40), so sentences aren't lost at the cut. |
| **`chunk_id`** | A unique name for each chunk. Needed by the vector database. |
| **Token** | A word or a piece of a word, which is how AI models count text. "unbelievable" might be 3 tokens. |
| **Embedding** (next step) | Turning a chunk into a list of numbers that captures its meaning. |
