# Step 2 (v3): Better Chunks, Step by Step

Version 3, Step 2. We make the chunks **smaller and cleaner**, and add the **Excel** sheets.

---

## 0. Where are we?

| Version | Chunking | Output file | Chunks |
|---|---|---|---|
| v1 | Cut every 200 words | `chunks.jsonl` | |
| v2 | Split by headings, whole lines, context header, max 200 words | `chunks_v2.jsonl` | 1,460 |
| **v3** | **v2 + max 80 words + clean-up + Excel** | **`chunks_v3.jsonl`** (new) | **1,965** |

We **reuse all the v2 functions**. v3 only adds 3 things:

| # | Change | Why |
|---|---|---|
| 1 | **Smaller chunks** (80 words, was 200) | One chunk = one clear topic |
| 2 | **Clean-up**: remove repeated chunks and cover pages | Less noise sent to Gemini |
| 3 | **Excel chunks** from `excel_sheets.jsonl` | Holidays, grades, tax slabs, overtime rules |

`chunks_v2.jsonl` is **not touched**. You can always go back.

---

## 1. Before you start

1. **Do the Step 1 Excel guide first** ([`Step_1/EXCEL_INGESTION_V3_GUIDE.md`](../Step_1/EXCEL_INGESTION_V3_GUIDE.md)). You need `Step_1/output/excel_sheets.jsonl`.
2. Open `rag_chatbot/Step_2_Chunking/step2chunking.ipynb`.
3. **Run the v2 (smart chunking) cells**, top to bottom, from `INPUT_FILES = [...]` down to `chunk_file`. We need these names from them:

| Name | What it is |
|---|---|
| `files` | All PDF + Word records, grouped by file |
| `count_words`, `pack_lines` | Count words; pack whole lines into chunks |
| `chunk_file` | One file → chunks (uses `MAX_WORDS`) |
| `MAX_WORDS` | Max words per chunk (200 in v2) |
| `json`, `Path`, `re` | Imported in those cells |

Then add the new cells below **at the end** of the notebook.

---

## 2. Build it step by step

### Step 2.1: Smaller chunks

In v2, one chunk could hold a whole table, with up to 200 words of **many topics**. Its vector becomes a **mix** of all of them, so it matches no question really well.

With 80 words, a chunk holds only 2 or 3 table rows, so there's **one topic** per chunk.

```python
MAX_WORDS = 80                 # was 200

chunks_v3 = []
for source, file_records in files.items():
    chunks_v3.extend(chunk_file(file_records))

print("Chunks:", len(chunks_v3))
```

You should see:

```
Chunks: 2109
```

1,460 → 2,109: more chunks, but each one is smaller.

- **Why does this work without changing `chunk_file`?** `chunk_file` → `chunk_section` → `pack_lines(section["lines"], MAX_WORDS)`. It reads `MAX_WORDS` when it runs, so the new value is used.
- Rows are still **never cut**, because `pack_lines` packs whole lines. A row longer than 80 words simply becomes a chunk on its own.

**This is how the leave table looks now** (chunk `Leave_Policy.pdf_s17_c1`):

```
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 4. Leave Types and Entitlements
Leave type: Casual Leave (CL); Annual entitlement: 8 days; ...; Encashable: No; Eligible roles: All except Interns
Leave type: Sick Leave (SL); Annual entitlement: 8 days; ...; Encashable: No; Eligible roles: All except Interns
```

Two rows, one topic.

**Why 80?** I tested the sizes with the v3 search (on the older PDF-only test file `RAG_Test_Questions.jsonl`):

| Words per chunk | Hit rate | MRR |
|---|---|---|
| 300 | 85% | 0.753 |
| 200 | 88% | 0.762 |
| 120 | 88% | 0.767 |
| **80** | **89%** | **0.806** |
| 50 | 86% | 0.775 |

Smaller is better until 80. At 50 the chunks are too small, and a row loses its neighbours.

### Step 2.2: LOOK at the noise first

Before deleting anything, let's see **what** we'd delete.

**a) Low-value sections.** Every document has a cover page, revision history and so on. Nobody asks about them, but they still show up in searches.

```python
import collections

LOW_VALUE_SECTIONS = ["Cover page", "Document Control", "Revision history",
                      "Cross-references", "Purpose of this document", "Policy Governance"]


def is_low_value(chunk):
    section = chunk["metadata"]["section"].lower()
    return any(name.lower() in section for name in LOW_VALUE_SECTIONS)


low = [c for c in chunks_v3 if is_low_value(c)]
print("Low-value chunks:", len(low))
```

You should see:

```
Low-value chunks: 135
```

- `any(...)` = True if **at least one** name is in the section title.
- We compare in **lowercase**, so `"Revision History"` and `"Revision history"` both match.

**b) Repeated text.** Some paragraphs are the same in many documents:

```python
def body_key(chunk):
    body = chunk["text"].split("\n", 1)[1]                 # the text WITHOUT the header line
    body = re.sub(r"\W+", " ", body).lower()               # ignore spaces, punctuation, capitals
    return (chunk["metadata"]["version"], body)


counts = collections.Counter(body_key(c) for c in chunks_v3 if not is_low_value(c))
extra = sum(n - 1 for n in counts.values() if n > 1)
print("Extra copies:", extra)
print("Most repeated:", max(counts.values()), "times")
```

You should see:

```
Extra copies: 41
Most repeated: 14 times
```

The most repeated chunk, found in 14 documents:

```
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 11. Role-wise Provisions: Leave
Role definitions are in the Employee Handbook (TN-HR-POL-001), section 'Role-wise Provisions'.
```

If a question matches this sentence, **6 copies** of it could fill all 6 places sent to Gemini.

- **Why skip the header?** The header is different in each document ("Leave Policy | ...", "Payroll Guidelines | ..."), but the **body** is the same.
- **Why `version` in the key?** An old 2025 rule and a new 2026 rule can have the same words. We must keep both, because the filter needs the `archived` one to stay `archived`.

### Step 2.3: Remove the noise

```python
def clean_chunks(chunks):
    kept = []
    seen = set()                       # bodies we already kept
    for chunk in chunks:
        if is_low_value(chunk):
            continue                   # skip cover pages, revision history, ...

        key = body_key(chunk)
        if key in seen:
            continue                   # we already have this text

        seen.add(key)
        kept.append(chunk)
    return kept


before = len(chunks_v3)
chunks_v3 = clean_chunks(chunks_v3)
print("Before:", before, " After:", len(chunks_v3))
```

You should see:

```
Before: 2109  After: 1933
```

2,109 − 135 low-value − 41 copies = **1,933** ✅

- The **first** copy is kept, the others are dropped.
- `set()` is like a list, but checking `key in seen` is very fast.

> ⚠️ After this, the bot can't answer *"Who approved the Leave Policy?"*, because that is on the cover page. If you need such questions, remove `"Cover page"` and `"Document Control"` from `LOW_VALUE_SECTIONS`.

### Step 2.4: Add the Excel chunks

`excel_sheets.jsonl` has **one record per sheet**, and each row is one line. We cut each sheet with the **same** `pack_lines` and `MAX_WORDS`, and add the same kind of header.

```python
def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def excel_chunks(sheets):
    chunks = []
    for sheet in sheets:
        meta = sheet["metadata"]
        header = f"{meta['source'].replace('.xlsx', '').replace('_', ' ')} | Reference | {meta['section']}"
        for i, lines in enumerate(pack_lines(sheet["text"].split("\n"), MAX_WORDS)):
            chunks.append({
                "chunk_id": f"{meta['source']}_{meta['sheet']}_c{i}",
                "text": header + "\n" + "\n".join(lines),
                "metadata": {
                    "source": meta["source"],
                    "category": meta["category"],
                    "doc_type": "xlsx",
                    "version": "reference",          # not current/archived: a sheet can have both years
                    "section": meta["section"],
                    "page": 0,
                    "chunk_index": i,
                },
            })
    return chunks


sheets = load_records(Path("../Step_1/output/excel_sheets.jsonl"))
excel = excel_chunks(sheets)
print("Excel sheets:", len(sheets))
print("Excel chunks:", len(excel))
print(excel[0]["text"][:300])
```

You should see:

```
Excel sheets: 8
Excel chunks: 32
Salary Structure | Reference | Assumptions
Parameter: Basic % of fixed CTC; 2025 (v3.0): 40%; 2026 (v4.0): 50%; Note: 2026: Code on Wages 50% rule
Parameter: HRA % of Basic; 2025 (v3.0): 40%; 2026 (v4.0): 40%; Note: Non-metro rate
...
```

- **Same metadata keys** as the PDF/Word chunks (`source`, `category`, `doc_type`, `version`, `section`, `page`, `chunk_index`). So Steps 3 to 6 work without changes.
- **`version: "reference"`**: the v2 filter hides only `archived`, so Excel chunks are always searched. The 2025 and 2026 values sit in the same line, each with its own label, so Gemini can tell them apart.
- **Chunk ID** = file + sheet + number, for example `Holiday_and_Overtime_Policy.xlsx_Holiday_Calendar_c0`. Always unique.

The biggest sheet, `Holiday_Calendar` (31 rows), becomes 12 chunks. The smallest, `Holiday_Summary`, becomes 1.

### Step 2.5: Save

```python
all_v3 = chunks_v3 + excel

OUTPUT_FILE = Path("output") / "chunks_v3.jsonl"
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk in all_v3:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Saved:", len(all_v3), "chunks")
```

You should see:

```
Saved: 1965 chunks
```

1,933 PDF/Word + 32 Excel = **1,965** ✅

---

## 3. Always CHECK the output

```python
with open("output/chunks_v3.jsonl", encoding="utf-8") as f:
    saved = [json.loads(line) for line in f]

body_words = [count_words(c["text"].split("\n", 1)[1]) for c in saved]

print("Total chunks:", len(saved))
print("Unique IDs?", len({c["chunk_id"] for c in saved}) == len(saved))
print("By version:", collections.Counter(c["metadata"]["version"] for c in saved))
print("By type:   ", collections.Counter(c["metadata"]["doc_type"] for c in saved))
print("Average words:", round(sum(body_words) / len(body_words)), " Biggest:", max(body_words))
print("Low-value left:", sum(is_low_value(c) for c in saved))
```

You should see:

```
Total chunks: 1965
Unique IDs? True
By version: Counter({'current': 1480, 'archived': 325, 'reference': 160})
By type:    Counter({'pdf': 1293, 'docx': 640, 'xlsx': 32})
Average words: 50  Biggest: 104
Low-value left: 0
```

| Check | Why |
|---|---|
| **Unique IDs? True** | ChromaDB refuses duplicate IDs in Step 4 |
| **3 versions** | The old-rule filter needs `archived` |
| **3 types** | PDF, Word and Excel are all there |
| **Average 50 words** | v2 was 64. Biggest 104 = one long row that is never cut. |
| **Low-value left: 0** | The clean-up worked |

---

## 4. All the new cells, together

The same code as section 2, without the "look" cells. Run it after the v2 cells.

```python
import collections

# 1. Smaller chunks
MAX_WORDS = 80

chunks_v3 = []
for source, file_records in files.items():
    chunks_v3.extend(chunk_file(file_records))


# 2. Clean-up
LOW_VALUE_SECTIONS = ["Cover page", "Document Control", "Revision history",
                      "Cross-references", "Purpose of this document", "Policy Governance"]


def is_low_value(chunk):
    section = chunk["metadata"]["section"].lower()
    return any(name.lower() in section for name in LOW_VALUE_SECTIONS)


def body_key(chunk):
    body = chunk["text"].split("\n", 1)[1]
    body = re.sub(r"\W+", " ", body).lower()
    return (chunk["metadata"]["version"], body)


def clean_chunks(chunks):
    kept = []
    seen = set()
    for chunk in chunks:
        if is_low_value(chunk):
            continue
        key = body_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        kept.append(chunk)
    return kept


chunks_v3 = clean_chunks(chunks_v3)


# 3. Excel chunks
def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def excel_chunks(sheets):
    chunks = []
    for sheet in sheets:
        meta = sheet["metadata"]
        header = f"{meta['source'].replace('.xlsx', '').replace('_', ' ')} | Reference | {meta['section']}"
        for i, lines in enumerate(pack_lines(sheet["text"].split("\n"), MAX_WORDS)):
            chunks.append({
                "chunk_id": f"{meta['source']}_{meta['sheet']}_c{i}",
                "text": header + "\n" + "\n".join(lines),
                "metadata": {
                    "source": meta["source"],
                    "category": meta["category"],
                    "doc_type": "xlsx",
                    "version": "reference",
                    "section": meta["section"],
                    "page": 0,
                    "chunk_index": i,
                },
            })
    return chunks


excel = excel_chunks(load_records(Path("../Step_1/output/excel_sheets.jsonl")))


# 4. Save
all_v3 = chunks_v3 + excel
with open(Path("output") / "chunks_v3.jsonl", "w", encoding="utf-8") as f:
    for chunk in all_v3:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Saved:", len(all_v3), "chunks")        # 1965
```

---

## 5. v2 vs v3: what changed

| | v2 | v3 |
|---|---|---|
| Max words per chunk | 200 | **80** |
| Average words per chunk | 64 | **50** |
| Cover pages, revision history | Included | **Removed** (135) |
| Repeated text | Included | **Removed** (41) |
| Excel | No | **32 chunks** |
| Total chunks | 1,460 | **1,965** |
| Output | `chunks_v2.jsonl` | **`chunks_v3.jsonl`** |

The **same** in both: split by headings, whole lines only, overlap of one line, context header, `current` / `archived` / `reference`.

---

## 6. Checklist

- [ ] `Step_1/output/excel_sheets.jsonl` exists (8 sheets)
- [ ] v2 smart chunking cells were run first
- [ ] `Chunks: 2109` after `MAX_WORDS = 80`
- [ ] `Before: 2109  After: 1933`
- [ ] `Excel chunks: 32`
- [ ] `Saved: 1965 chunks`
- [ ] `Unique IDs? True` and `Low-value left: 0`

---

## 7. What this version does NOT handle yet

| # | Problem | Example | For now |
|---|---|---|---|
| 1 | **Questions about a whole table** | "Which leave type has the most days?" | Rows are in several chunks. The re-ranker (v3 Step 3) and up to 8 chunks help. |
| 2 | **Small chunks lose nearby details** | A rule and its exception are in the next chunk | Later: "parent-child" chunks (search small, send the bigger section). |
| 3 | **Almost-the-same text** | Two paragraphs with one different word | Only **exact** copies are removed. That's on purpose: one word can change a rule. |
| 4 | **Cover page questions** | "Who approved the Leave Policy?" | Removed on purpose. Put the names back in if you need them. |

---

## 8. Next step

New chunks need **new vectors** and a **new collection**, `technova_v3`.
Go to the v3 guide, **Step 2: Build the new database**: [`Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md`](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md)

```
Step 1                     Step 2 (this guide)          v3 guide, Step 2
pages.jsonl          ┐
docx_sections.jsonl  ├──→  chunks_v3.jsonl  ─────────→  technova_v3 database
excel_sheets.jsonl   ┘     (1,965 chunks)
```

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Chunk size (`MAX_WORDS`)** | The most words in one chunk (the header line is extra). |
| **Noise** | Text sent to Gemini that doesn't help answer the question. |
| **Low-value section** | A section nobody asks about: cover page, revision history, and so on. |
| **Duplicate** | A chunk whose body is exactly the same as one we already kept. |
| **`set()`** | A collection with no repeats. `x in my_set` is very fast. |
| **`re.sub(r"\W+", " ", text)`** | Replaces every run of non-letters (spaces, commas, dots) with one space. |
| **`version: "reference"`** | Not a current or old rule, just facts. Never hidden by the filter. |
| **Context header** | The first line of a chunk: document, current or old, section. |
