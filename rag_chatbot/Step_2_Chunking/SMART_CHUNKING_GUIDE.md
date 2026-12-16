# Step 2 Upgrade: Smart Chunking for PDFs + DOCX (with Tables)

In `CHUNKING_GUIDE.md` we built the **simplest** chunker: cut every PDF page into pieces of 200 words.

Since then, Step 1 got much better:

| Step 1 upgrade | Guide | Output |
|---|---|---|
| PDF tables become **self-describing rows** (`Leave type: Casual Leave; Carry forward: No ...`) | `PDF_TABLES_GUIDE.md` | `Step_1/output/pages.jsonl` (one record per **page**) |
| **Word files** are read too, including their tables | `DOCX_INGESTION_GUIDE.md` | `Step_1/output/docx_sections.jsonl` (one record per **section**) |

The old chunker doesn't know about any of this. In this guide we build a **smart chunker** that:

1. reads **both** files (PDF + DOCX),
2. **never cuts a table row** in half,
3. cuts at **headings**, so one chunk = one topic,
4. labels every chunk as **current** (2026), **archived** (2025) or **reference**,
5. starts every chunk with a short **context header**.

All numbers in this guide are **real measurements** on your 15 documents.

> This guide replaces **Phase B + C** of `Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_GUIDE.md` using the Step 1 files **you already built**. It produces the **same kind of file** (`chunks_v2.jsonl`, with a `version` label), so Phases D, E and F of Step 7 work unchanged.

---

## 0. Before you start: re-create `pages.jsonl` WITH tables

The chunker can only keep table rows whole if Step 1 **wrote** them as rows. Check your `pages.jsonl` first:

```python
import json

with open("../Step_1/output/pages.jsonl", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

page_11 = [p for p in pages if p["metadata"]["source"] == "Leave_Policy.pdf" and p["metadata"]["page"] == 11][0]
print(page_11["text"][:300])
```

| You see | Meaning |
|---|---|
| `Leave type: Casual Leave (CL); Annual entitlement: 8 days; ...` | ✅ Tables are in. Go on. |
| `Leave type` / `Annual` / `entitlement` / `Credited / accrued` ... (one word per line) | ❌ This is the **old** file. Run `simple_ingestion_tables.py` from `PDF_TABLES_GUIDE.md` first (about 5½ minutes). |

> In your Step 1 notebook you **defined** the new table-aware `read_pdf`, but the **save** cell must run **after** it. Otherwise `pages.jsonl` still holds the old text.

Also check that `Step_1/output/docx_sections.jsonl` exists (219 lines).

---

## 1. What is wrong with the current chunker? (measured)

I ran your current `step2chunking.ipynb` on the **new, table-aware** `pages.jsonl`:

| # | Problem | Evidence (real numbers) |
|---|---|---|
| 1 | **DOCX files are ignored** | It only reads `pages.jsonl`. The 219 DOCX sections never become chunks, so **0 of 6 Word files** can be searched. |
| 2 | **Table rows are cut in half** | It cuts after exactly 200 words. Of the 263 cuts inside a page, **246 fall in the middle of a line**, and **100 fall in the middle of a table row**. |
| 3 | **Topics are mixed** | **272 of 475 chunks** (57%) contain **2 or more headings**, e.g. the end of "4.5 Maternity Leave" + the start of "4.6 Adoption Leave". |
| 4 | **Sections are cut at page breaks** | Each page is chunked on its own, so a rule that continues on the next page is split into two chunks. |
| 5 | **Old and new rules look the same** | Every document has a **Part B** with the old **2025** rules (e.g. casual leave **7** days vs **8** today). Nothing in the chunk says "old". |
| 6 | **Chunks don't say what they are** | A chunk like `G3: 60` doesn't say *"Notice Period Policy, notice by grade"*. |
| 7 | **It would crash on DOCX** | It uses `meta['page']` in the chunk ID. DOCX records have no `page` → `KeyError: 'page'`. |

Here's a real cut row (problem 2), from Leave_Policy.pdf page 7 (the revision-history table):

```
end of chunk 1:    "... Version: 4.0; Effective date: 1 April 2026; Summary of change: Annual revision
                    aligned with the Labour Codes effective 21 November 2025 and business changes
                    (summary below); Approved by:"
start of chunk 2:  "Chief People Officer ..."
```

Chunk 1 says *"Approved by:"* ... and stops. The answer is in a different chunk.

Step 1 worked hard to make every row **self-describing**. A chunker that cuts by word count throws that work away.

---

## 2. Chunking strategies: which ones do we need?

There are many ways to chunk. Here are the common ones, in plain words:

| Strategy | How it cuts | Good for | Do we use it? |
|---|---|---|---|
| **Fixed-size** | Every N words, with overlap | Quick start, messy text | ❌ That's the old chunker (problems 2–4) |
| **Sentence / recursive** | At paragraph breaks, then sentences, then words | Plain prose (articles, books) | ❌ Our text is mostly short rules and table rows |
| **Structure-based** (by headings) | At the document's own headings (`4.5 Maternity Leave`) | Documents with clear numbering, **like ours** | ✅ **Yes**: one chunk = one topic |
| **Line-based packing** | Only **between** lines, never inside one | Text with table rows that must stay whole | ✅ **Yes**: no row is ever cut |
| **Context header** (contextual chunking) | Adds "document \| version \| section" to the top of each chunk | Any RAG system | ✅ **Yes**: the chunk says what it is |
| **Metadata labels** | Adds `version`, `section`, `doc_type` to each chunk | Filtering in the database | ✅ **Yes**: lets Step 5 hide old 2025 rules |
| **Semantic chunking** | Embeds every sentence and cuts where the meaning changes | Long text **without** headings | ❌ Not needed: our headings already tell us where topics change. And it's slow. |
| **Parent–child (small-to-big)** | Search small chunks, give the LLM the bigger parent section | When small chunks lack context | ⏭️ Maybe later (see section 8) |
| **LLM-based chunking** | An LLM decides where to cut | Hard, messy documents | ❌ Costs money, slow, and our documents are well structured |

> **Rule of thumb:** use the **structure your documents already have**. Our documents are numbered (`4.`, `4.5`, `B4.`, `C1.`) and have **Part A / B / C**. That's free, exact information, so we use it instead of guessing.

**Our recipe = structure-based + line packing + context header + metadata labels.**

---

## 3. The plan

```
 pages.jsonl (PDF, per page)  ─┐
                               ├─►  A. load both files
 docx_sections.jsonl (DOCX)   ─┘
                                    B. per document: put all lines back in order  (pages are joined!)
                                    C. find "Part A/B/C" titles  → version label
                                       find numbered headings    → where to cut
                                    D. split the document into sections
                                    E. pack WHOLE lines into chunks of up to 200 words
                                    F. add the context header + metadata
                                    G. save  →  output/chunks_v2.jsonl
```

The key idea: **a line is the smallest piece we ever handle.** A table row is one line, so it can never be cut.

---

## 4. Build it step by step

Work in a notebook in `rag_chatbot/Step_2_Chunking/` (that's why the paths start with `"../"`). Run each step and **look at the output** before going on.

### Step 4.1: Load BOTH Step 1 files

```python
import json
from pathlib import Path

INPUT_FILES = [
    Path("../Step_1/output/pages.jsonl"),           # PDFs (one record per page)
    Path("../Step_1/output/docx_sections.jsonl"),   # DOCX (one record per section)
]


def load_records(paths):
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    return records


records = load_records(INPUT_FILES)
print("Records loaded:", len(records))
```

**You should see:** `Records loaded: 449` (230 PDF pages + 219 DOCX sections).

### Step 4.2: Group the records by document

We want to chunk **one document at a time**, so we group the records by their `source` file name.

```python
def group_by_file(records):
    files = {}
    for record in records:
        source = record["metadata"]["source"]
        if source not in files:
            files[source] = []          # first time we see this file: start an empty list
        files[source].append(record)
    return files


files = group_by_file(records)
print("Files:", len(files))
for source, file_records in files.items():
    print(f"  {source:<35} {len(file_records)} records")
```

**You should see 15 files:**

```
Files: 15
  Employee_Handbook.pdf               43 records
  Leave_Policy.pdf                    44 records
  ...
  Work_From_Home_Policy.docx          38 records
  ...
  Notice_Period_Policy.docx           28 records
```

- A **dictionary** (`{}`) maps a key to a value: here, file name → list of its records.
- The records stay **in their original order** (page 1, 2, 3 ... or section 1, 2, 3 ...). That matters for the next step.

### Step 4.3: One document → one long list of lines

Now we **join all pages of a document** into one long list of lines. This fixes problem 4: a section that continues on the next page is no longer cut at the page break.

We keep the **page number** next to each line, so we can still cite pages later.

```python
def file_to_lines(records):
    lines = []
    for record in records:
        page = record["metadata"].get("page", 0)        # DOCX has no page -> 0
        for line in record["text"].split("\n"):
            line = line.strip()
            if line != "":
                lines.append((line, page))              # a pair: (text, page number)
    return lines


lines = file_to_lines(files["Leave_Policy.pdf"])
print("Lines:", len(lines))
for item in lines[100:104]:
    print(item)
```

**You should see:**

```
Lines: 1271
("Leave applied with shorter notice may still be approved at the manager's discretion. Leave for", 10)
('illness, bereavement or emergencies does not need advance notice but must be applied in NovaHR', 10)
('within 3 working days of returning to work, otherwise the days are marked LOP.', 10)
('3.5 Maximum continuous leave', 10)
```

- **`.get("page", 0)`** returns the page if it exists, otherwise `0`. DOCX records have no page, so they get `0` and nothing crashes (problem 7 fixed).
- **`(line, page)`** is a **tuple**: two values kept together, like a tiny list.
- See the last line? `3.5 Maximum continuous leave` is a **heading**. That's where we want to cut.

### Step 4.4: Recognise Part titles and headings

Two kinds of special lines:

**1. Part titles** tell us **which version** of the rules follows:

```
Part A - Current Policy (Version 4.0)     → everything after this is "current"
Part B - Archived Version 3.0 (2025)      → everything after this is "archived"
Part C - Reference                        → everything after this is "reference"
```

**2. Headings** tell us **where a topic starts**. In all 15 documents they are **numbered**:

```
4. Leave Types and Entitlements     (chapter)
4.5 Maternity Leave                 (section)
B4. Accrual and Pro-ration          (section in Part B)
C1. Version Comparison: ...         (section in Part C)
```

We recognise them with **regular expressions** (patterns for text):

```python
import re

PART_PATTERN = re.compile(r"^Part [ABC] - ")
HEADING_PATTERN = re.compile(r"^[BC]?\d+(\.\d+)*\.? [A-Z]")

UNNUMBERED_HEADINGS = ["Cover page", "Document Control"]     # the only headings without a number


def is_part_title(line):
    return PART_PATTERN.match(line) is not None


def is_heading(line):
    if line in UNNUMBERED_HEADINGS:
        return True
    if len(line.split()) > 12 or line.endswith("."):
        return False                 # headings are short and don't end with a full stop
    return HEADING_PATTERN.match(line) is not None
```

How to read `^[BC]?\d+(\.\d+)*\.? [A-Z]`, piece by piece:

| Piece | Means | Matches in `B4.5 Maternity` |
|---|---|---|
| `^` | at the **start** of the line | |
| `[BC]?` | maybe a `B` or a `C` | `B` |
| `\d+` | one or more digits | `4` |
| `(\.\d+)*` | then maybe `.5`, `.12`, ... (any number of times) | `.5` |
| `\.?` | maybe a dot | |
| ` [A-Z]` | a space, then a **capital** letter | ` M` |

Test it on real lines:

```python
tests = [
    "Part B - Archived Version 3.0 (2025)",
    "4.5 Maternity Leave",
    "B4. Accrual and Pro-ration",
    "Document Control",
    "12 weeks. Maternity leave is paid at",
    "Leave type: Casual Leave (CL); Annual entitlement: 8 days",
    "1. Submit the request in NovaHR before the leave starts.",
]
for t in tests:
    print(f"{t[:45]:<47} part={is_part_title(t)!s:<6} heading={is_heading(t)}")
```

**You should see:**

```
Part B - Archived Version 3.0 (2025)            part=True   heading=False
4.5 Maternity Leave                             part=False  heading=True
B4. Accrual and Pro-ration                      part=False  heading=True
Document Control                                part=False  heading=True
12 weeks. Maternity leave is paid at            part=False  heading=False
Leave type: Casual Leave (CL); Annual entitle   part=False  heading=False
1. Submit the request in NovaHR before the le   part=False  heading=False
```

- `12 weeks. Maternity ...` is **not** a heading: after `12 ` comes a small `w`.
- `1. Submit the request ...` is **not** a heading: it ends with a full stop.

> **How good is it?** I compared it with the **real** headings: Word's `Heading 1`/`Heading 2` styles for DOCX, and the bold 12pt+ fonts for PDF.
> - DOCX: **514 of 520** headings found. The 6 missing ones are all `Document Control`, which has no number. That's why it's in `UNNUMBERED_HEADINGS`.
> - PDF: **934 of 949** headings found. The misses are cover-page titles and the **second line** of a few headings that wrap onto two lines. Both are harmless.
> - Only **6 false** headings: the cover-page date `31 March 2027` (a number + a capital letter). Also harmless: it just starts a tiny cover-page section.

### Step 4.5: Split one document into sections

Same "boxes" idea as the DOCX guide:

- Start with a box called `"Cover page"`.
- At a **heading** or a **Part title**: close the box, open a new one.
- At a **Part title**: also remember the new Part (`A`, `B` or `C`).
- Every other line goes **into the current box**.

```python
def split_into_sections(lines):
    sections = []
    part = "0"                                            # "0" = before Part A (cover, document control)
    current = {"title": "Cover page", "part": part, "page": 0, "lines": []}

    for line, page in lines:
        if is_part_title(line):
            part = line[5]                                # "Part B - Archived ..." -> "B"

        if is_part_title(line) or is_heading(line):
            sections.append(current)                      # close the old box
            current = {"title": line, "part": part, "page": page, "lines": []}
        else:
            if not current["lines"] and current["page"] == 0:
                current["page"] = page                    # the cover page box gets its page here
            current["lines"].append(line)

    sections.append(current)                              # don't forget the LAST box
    return sections


sections = split_into_sections(lines)
print("Sections:", len(sections))
for s in sections[18:23]:
    print(f"part {s['part']} | page {s['page']:>2} | {s['title']} -> {len(s['lines'])} lines")
```

**You should see:**

```
Sections: 179
part A | page 11 | 4.2 Sick Leave (SL) -> 10 lines
part A | page 12 | 4.3 Earned Leave (EL) -> 5 lines
part A | page 12 | 4.4 Intern Leave -> 4 lines
part A | page 12 | 4.5 Maternity Leave -> 13 lines
part A | page 12 | 4.6 Adoption and Commissioning Mother Leave -> 3 lines
```

"4.5 Maternity Leave" and "4.6 Adoption Leave" are now **separate**. Problem 3 is fixed.

- `line[5]` takes the 6th character (Python counts from 0): `"Part B - ..."` → `"B"`.
- `page` is the page where the section **starts**. That's the page to cite.

> **Why does this work for DOCX too?** In `docx_sections.jsonl`, each record is a `Heading 1` section, and its first line is the heading (`4. Eligibility`). The `Heading 2` lines (`4.1 Roles ...`) are inside the text, and they are numbered too. So the **same** `is_heading` finds both levels, and DOCX sections get split into smaller topics as well.

### Step 4.6: Pack WHOLE lines into chunks

Most sections are short (fits in one chunk), but some are long. A long section must be split, but **only between lines**.

Think of **packing a suitcase**: keep adding **whole** lines until the next one doesn't fit (over 200 words). Then close the suitcase and start a new one. The **last line** of the closed suitcase is copied into the new one: that's the **overlap** (like the 40 words in the old chunker, but it never cuts a line).

```python
def count_words(line):
    return len(line.split())


def pack_lines(lines, max_words):
    chunks = []
    current = []              # the suitcase we are filling
    current_words = 0

    for line in lines:
        n = count_words(line)
        if current and current_words + n > max_words:       # this line doesn't fit
            chunks.append(current)                          # close the suitcase
            last = current[-1]
            if count_words(last) + n <= max_words:          # overlap: start with the last line
                current = [last]
                current_words = count_words(last)
            else:
                current = []
                current_words = 0
        current.append(line)
        current_words += n

    if current:
        chunks.append(current)                              # the last, half-full suitcase
    return chunks
```

Test it by hand with 4 lines of 90, 90, 90 and 30 words:

```python
a = " ".join(["a"] * 90)
b = " ".join(["b"] * 90)
c = " ".join(["c"] * 90)
d = " ".join(["d"] * 30)

for i, chunk in enumerate(pack_lines([a, b, c, d], 200), start=1):
    print(f"chunk {i}:", [f"{line[0]}({count_words(line)})" for line in chunk])
```

**You should see:**

```
chunk 1: ['a(90)', 'b(90)']
chunk 2: ['b(90)', 'c(90)']      ← "b" repeated as overlap
chunk 3: ['c(90)', 'd(30)']      ← "c" repeated as overlap
```

> **Why is it safe to split a table between two chunks?** Because Step 1 made every row **self-describing**. A row like `Grade / category: Notice (calendar days)` ... `G3: 60`, or `Leave type: Sick Leave (SL); Encashable: No`, makes sense **alone**. It doesn't need the header row from the top of the table. That's exactly why we did the table work in Step 1.

> **What if one line is longer than 200 words?** It would get a chunk of its own (a bit bigger than 200). In our data the longest line is **104 words**, so this never happens.

### Step 4.7: The context header

Every chunk starts with **one line** saying what it is:

```python
VERSION_LABEL = {
    "current": "Current policy (version 4.0, effective 1 April 2026)",
    "archived": "ARCHIVED old policy (version 3.0, 2025) - no longer applies",
    "reference": "Reference",
}


def make_header(source, version, title):
    document_name = Path(source).stem.replace("_", " ")     # "Leave_Policy.pdf" -> "Leave Policy"
    return f"{document_name} | {VERSION_LABEL[version]} | {title}"


print(make_header("Leave_Policy.pdf", "archived", "B4. Accrual and Pro-ration"))
```

**You should see:**

```
Leave Policy | ARCHIVED old policy (version 3.0, 2025) - no longer applies | B4. Accrual and Pro-ration
```

The header helps in **two** places:

1. **Search (Step 5):** the header is part of the text that gets embedded. So a chunk with just `G3: 60` now also contains the words *Notice Period Policy* and *Notice Period by Grade*, and a question about "notice period" can find it.
2. **The LLM (Step 6):** it reads "ARCHIVED ... no longer applies" and won't present an old 2025 rule as today's rule.

- `Path(source).stem` is the file name **without** the extension: `"Leave_Policy.pdf"` → `"Leave_Policy"`.

### Step 4.8: One section → chunk records (with metadata)

Now we put it all together. First, the **version** of each Part:

```python
VERSION_OF_PART = {"0": "reference", "A": "current", "B": "archived", "C": "reference"}

MAX_WORDS = 200      # body words per chunk (the header is extra)
MIN_WORDS = 5        # skip sections with fewer words than this
```

- **"0"** = everything **before** Part A (cover page, document control), so it's reference information.

```python
def chunk_section(section, section_number, base_meta):
    body_words = sum(count_words(line) for line in section["lines"])
    if body_words < MIN_WORDS:
        return []                                       # heading with (almost) nothing under it

    version = VERSION_OF_PART[section["part"]]
    header = make_header(base_meta["source"], version, section["title"])

    records = []
    for i, chunk_lines in enumerate(pack_lines(section["lines"], MAX_WORDS)):
        records.append({
            "chunk_id": f"{base_meta['source']}_s{section_number}_c{i}",
            "text": header + "\n" + "\n".join(chunk_lines),
            "metadata": {
                "source": base_meta["source"],
                "category": base_meta["category"],
                "doc_type": Path(base_meta["source"]).suffix[1:],   # "pdf" or "docx"
                "version": version,                                 # current / archived / reference
                "section": section["title"],
                "page": section["page"],                            # 0 for DOCX
                "chunk_index": i,
            },
        })
    return records


def chunk_file(records):
    base_meta = records[0]["metadata"]                  # source + category are the same for the whole file
    lines = file_to_lines(records)
    sections = split_into_sections(lines)

    chunks = []
    for number, section in enumerate(sections, start=1):
        chunks.extend(chunk_section(section, number, base_meta))
    return chunks


chunks = chunk_file(files["Leave_Policy.pdf"])
print("Leave_Policy.pdf ->", len(chunks), "chunks")
print(chunks[30]["chunk_id"], chunks[30]["metadata"])
```

**You should see:**

```
Leave_Policy.pdf -> 184 chunks
Leave_Policy.pdf_s29_c1 {'source': 'Leave_Policy.pdf', 'category': 'HR Policies', 'doc_type': 'pdf', 'version': 'current', 'section': '4.12 Special Leave', 'page': 13, 'chunk_index': 1}
```

About the **chunk ID** `Leave_Policy.pdf_s29_c1`:

- `s29` = section number 29 of this file, `c1` = the 2nd chunk of that section (counting from 0).
- It's **unique** for PDF and DOCX alike, and it doesn't need `page` (problem 7 fixed). ChromaDB refuses duplicate IDs, so this matters.

About the **metadata**:

- **`version`** is the most important new field. In Step 5 we can tell the database: "**don't** give me archived chunks" (unless the user asks about the 2025 rules).
- **`page`** is `0` for DOCX. We use `0` instead of leaving it out, because ChromaDB metadata **can't** hold "nothing" (`None`), and your Step 4 prints `meta['page']`.
- **`suffix[1:]`**: `Path("x.pdf").suffix` is `".pdf"`, and `[1:]` drops the dot → `"pdf"`.

### Step 4.9: Chunk ALL files and save

```python
OUTPUT_FILE = Path("output") / "chunks_v2.jsonl"

all_chunks = []
for source, file_records in files.items():
    chunks = chunk_file(file_records)
    print(f"{source:<35} -> {len(chunks)} chunks")
    all_chunks.extend(chunks)

OUTPUT_FILE.parent.mkdir(exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Total chunks:", len(all_chunks))
```

We save to a **new** file, `chunks_v2.jsonl`. Your old `chunks.jsonl` stays, so you can always compare.

---

## 5. The complete file

Save as **`rag_chatbot/Step_2_Chunking/smart_chunking.py`**:

```python
"""
SMART CHUNKING (PDF + DOCX, table-aware, section-aware)
-------------------------------------------------------
1. Load BOTH Step 1 files: pages.jsonl (PDF) and docx_sections.jsonl (DOCX)
2. Put each file's lines back in order (one long list per document)
3. Follow the Part titles to label every line: current / archived / reference
4. Split each document into sections at the numbered headings ("4.5 Maternity Leave")
5. Pack WHOLE lines into chunks of up to 200 words (a table row is never cut)
6. Start every chunk with a context header: document | version | section
7. Save everything to output/chunks_v2.jsonl
"""
import json
import re
from pathlib import Path


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                         # rag_chatbot/Step_2_Chunking
STEP1_OUTPUT = THIS_FOLDER.parent / "Step_1" / "output"
INPUT_FILES = [STEP1_OUTPUT / "pages.jsonl", STEP1_OUTPUT / "docx_sections.jsonl"]
OUTPUT_FILE = THIS_FOLDER / "output" / "chunks_v2.jsonl"

MAX_WORDS = 200      # body words per chunk (the header is extra)
MIN_WORDS = 5        # skip sections with fewer words than this

VERSION_OF_PART = {"0": "reference", "A": "current", "B": "archived", "C": "reference"}

VERSION_LABEL = {
    "current": "Current policy (version 4.0, effective 1 April 2026)",
    "archived": "ARCHIVED old policy (version 3.0, 2025) - no longer applies",
    "reference": "Reference",
}

UNNUMBERED_HEADINGS = ["Cover page", "Document Control"]


# ---------------------------------------------------------------
# Step A: load both Step 1 files, grouped by document
# ---------------------------------------------------------------
def load_records(paths):
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    return records


def group_by_file(records):
    files = {}
    for record in records:
        source = record["metadata"]["source"]
        if source not in files:
            files[source] = []
        files[source].append(record)
    return files


# ---------------------------------------------------------------
# Step B: one file -> one long list of (line, page)
# ---------------------------------------------------------------
def file_to_lines(records):
    lines = []
    for record in records:
        page = record["metadata"].get("page", 0)        # DOCX has no page -> 0
        for line in record["text"].split("\n"):
            line = line.strip()
            if line != "":
                lines.append((line, page))
    return lines


# ---------------------------------------------------------------
# Step C: recognise Part titles and headings
# ---------------------------------------------------------------
PART_PATTERN = re.compile(r"^Part [ABC] - ")
HEADING_PATTERN = re.compile(r"^[BC]?\d+(\.\d+)*\.? [A-Z]")


def is_part_title(line):
    return PART_PATTERN.match(line) is not None


def is_heading(line):
    if line in UNNUMBERED_HEADINGS:
        return True
    if len(line.split()) > 12 or line.endswith("."):
        return False
    return HEADING_PATTERN.match(line) is not None


# ---------------------------------------------------------------
# Step D: one file -> list of sections
# ---------------------------------------------------------------
def split_into_sections(lines):
    sections = []
    part = "0"
    current = {"title": "Cover page", "part": part, "page": 0, "lines": []}

    for line, page in lines:
        if is_part_title(line):
            part = line[5]                               # "Part B - Archived ..." -> "B"

        if is_part_title(line) or is_heading(line):
            sections.append(current)
            current = {"title": line, "part": part, "page": page, "lines": []}
        else:
            if not current["lines"] and current["page"] == 0:
                current["page"] = page
            current["lines"].append(line)

    sections.append(current)
    return sections


# ---------------------------------------------------------------
# Step E: pack whole lines into chunks
# ---------------------------------------------------------------
def count_words(line):
    return len(line.split())


def pack_lines(lines, max_words):
    chunks = []
    current = []
    current_words = 0

    for line in lines:
        n = count_words(line)
        if current and current_words + n > max_words:
            chunks.append(current)
            last = current[-1]
            if count_words(last) + n <= max_words:
                current = [last]
                current_words = count_words(last)
            else:
                current = []
                current_words = 0
        current.append(line)
        current_words += n

    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------
# Step F: one section -> chunk records (header + metadata)
# ---------------------------------------------------------------
def make_header(source, version, title):
    document_name = Path(source).stem.replace("_", " ")     # "Leave_Policy.pdf" -> "Leave Policy"
    return f"{document_name} | {VERSION_LABEL[version]} | {title}"


def chunk_section(section, section_number, base_meta):
    body_words = sum(count_words(line) for line in section["lines"])
    if body_words < MIN_WORDS:
        return []

    version = VERSION_OF_PART[section["part"]]
    header = make_header(base_meta["source"], version, section["title"])

    records = []
    for i, chunk_lines in enumerate(pack_lines(section["lines"], MAX_WORDS)):
        records.append({
            "chunk_id": f"{base_meta['source']}_s{section_number}_c{i}",
            "text": header + "\n" + "\n".join(chunk_lines),
            "metadata": {
                "source": base_meta["source"],
                "category": base_meta["category"],
                "doc_type": Path(base_meta["source"]).suffix[1:],   # "pdf" or "docx"
                "version": version,
                "section": section["title"],
                "page": section["page"],
                "chunk_index": i,
            },
        })
    return records


def chunk_file(records):
    base_meta = records[0]["metadata"]
    lines = file_to_lines(records)
    sections = split_into_sections(lines)

    chunks = []
    for number, section in enumerate(sections, start=1):
        chunks.extend(chunk_section(section, number, base_meta))
    return chunks


# ---------------------------------------------------------------
# Step G: run everything and save
# ---------------------------------------------------------------
def main():
    records = load_records(INPUT_FILES)
    files = group_by_file(records)
    print(f"Records loaded: {len(records)} from {len(files)} files\n")

    all_chunks = []
    for source, file_records in files.items():
        chunks = chunk_file(file_records)
        print(f"{source:<35} -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### How to run it

```bash
cd rag_chatbot\Step_2_Chunking
..\..\ragenv\Scripts\python.exe smart_chunking.py
```

### What you should see

Real output (it takes **less than a second**: no PDF reading, just text work):

```
Records loaded: 449 from 15 files

Employee_Handbook.pdf               -> 189 chunks
Leave_Policy.pdf                    -> 184 chunks
Payroll_Guidelines.pdf              -> 127 chunks
Attendance_Policy.pdf               -> 101 chunks
Health_Insurance_Policy.pdf         -> 89 chunks
PF_and_Gratuity_Guidelines.pdf      -> 70 chunks
Data_Security_Policy.pdf            -> 62 chunks
IT_Handbook.pdf                     -> 63 chunks
Resignation_Policy.pdf              -> 58 chunks
Work_From_Home_Policy.docx          -> 138 chunks
Bonus_Increment_Policy.docx         -> 114 chunks
Shift_Management_Policy.docx        -> 100 chunks
Medical_Reimbursement_Policy.docx   -> 58 chunks
Laptop_and_Asset_Policy.docx        -> 56 chunks
Notice_Period_Policy.docx           -> 51 chunks

Total chunks: 1460
Saved to: ...\rag_chatbot\Step_2_Chunking\output\chunks_v2.jsonl
```

---

## 6. Always CHECK the output

```python
import json, collections

with open("output/chunks_v2.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

print("Total chunks:", len(chunks))
print("Unique IDs?", len(set(c["chunk_id"] for c in chunks)) == len(chunks))
print(collections.Counter(c["metadata"]["version"] for c in chunks))
print(collections.Counter(c["metadata"]["doc_type"] for c in chunks))

for c in chunks:
    if c["metadata"]["source"] == "Notice_Period_Policy.docx" and c["metadata"]["section"].startswith("2."):
        print(c["chunk_id"], c["metadata"])
        print(c["text"][:400])
```

**You should see:**

```
Total chunks: 1460
Unique IDs? True
Counter({'current': 1078, 'archived': 225, 'reference': 157})
Counter({'pdf': 943, 'docx': 517})
Notice_Period_Policy.docx_s8_c0 {'source': 'Notice_Period_Policy.docx', 'category': 'Resignation and Exit Management', 'doc_type': 'docx', 'version': 'current', 'section': '2. Notice Period by Grade and Category', 'page': 0, 'chunk_index': 0}
Notice Period Policy | Current policy (version 4.0, effective 1 April 2026) | 2. Notice Period by Grade and Category
Version 4.0 applies to resignations submitted on or after 1 April 2026. The same notice applies when the company ends employment (or pay in lieu).
Grade / category: Notice (calendar days)
Intern: 7
Probation: 30
Contract: 30
G1: 45
...
```

And a PDF table chunk: every row is **whole**, and the chunk says what it is:

```
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 4. Leave Types and Entitlements
The table summarises annual entitlements for a full leave year in version 4.0. ...
Leave type: Casual Leave (CL); Annual entitlement: 8 days; Credited / accrued: Pro-rata credit on 1 April or on joining; Carry forward: No - lapses on 31 March; Encashable: No; Eligible roles: All except Interns
Leave type: Sick Leave (SL); Annual entitlement: 8 days; ...
```

**Checklist:**

- [ ] **15** different `source` files (9 PDF + 6 DOCX)
- [ ] Every `chunk_id` is unique
- [ ] All three versions appear: `current`, `archived`, `reference`
- [ ] Leave_Policy.pdf chunks with `"version": "archived"` are on pages **38 to 46**, exactly Part B (open the PDF and check!)
- [ ] `"4.5 Maternity Leave"` is its own section, `page` 12
- [ ] No chunk ends in the middle of a table row (every row line ends where it should)
- [ ] DOCX chunks have `"page": 0` and a real `section` name

---

## 7. Old vs new: what changed

| | Old chunker (`chunks.jsonl`) | Smart chunker (`chunks_v2.jsonl`) |
|---|---|---|
| Files | 9 PDFs | **9 PDFs + 6 DOCX** |
| Chunks | 475 | **1,460** |
| Words per chunk | 33 to 200 (average 160) | 5 to 200 (average **63**) + header |
| Cut in the middle of a table row | **100** times | **never** |
| Chunks mixing 2+ topics | **272** (57%) | **none**: one section per chunk |
| Section split at a page break | yes | **no**: pages are joined first |
| Old 2025 rules labelled | no | **yes**: 225 chunks are `archived` |
| Says what it is (header) | no | **yes** |

> **Why so many more chunks?** Each **section** is now its own chunk, and most sections are short. Smaller, single-topic chunks give **more precise** search. Only **57** sections were long enough to need more than one chunk.

> **Is that too small?** Very small chunks can lack context. That's why the **header** is there: even a 10-word chunk says which document, version and section it belongs to. Step 7 measured a very similar design (sections + whole lines + header + version filter): it found the right fact in the **top 4** for **23 of 24** questions (it was 17 of 24 before). After Steps 3 and 4, run Step 7's `eval_retrieval.py` to measure **your** numbers.

---

## 8. Next steps

### Re-run Steps 3 and 4 (in order!)

This is **Phase D** of the Step 7 guide: 2 small changes in each notebook.

**Step 3 (embeddings):**

```python
INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v2.jsonl")      # was chunks.jsonl
OUTPUT_FILE = OUTPUT_FOLDER / "embeddings_v2.jsonl"                 # was embeddings.jsonl
```

**Step 4 (vector database):**

```python
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v2.jsonl")   # was embeddings.jsonl
COLLECTION_NAME = "technova_v2"                                         # was technova_policies
```

Check: `collection.count()` → **1460**.

Your Step 4 code stores `row["metadata"]` as it is, so `version`, `section` and `doc_type` go into the database **automatically**.

### Then use the new metadata (Step 5)

- **Hide old rules:** follow **Phase E** of the Step 7 guide (`retriever_v2.py` with `VERSION_FILTER = True`). It uses `where={"version": {"$ne": "archived"}}`, which works because every chunk now has a `version`.
- **Better citations:** DOCX chunks have `page` 0, so cite the **section** instead:

```python
where = f"page {meta['page']}" if meta["page"] else meta["section"]
print(f"[Source: {meta['source']}, {where}]")
```

### What this version does NOT handle yet

| # | Issue | Example | Fix later |
|---|---|---|---|
| 1 | **Headings that wrap onto 2 lines** (PDF) | `15. Worked Examples: Joiners, Loss of Pay and Exit` + `Encashment` (Leave_Policy.pdf, page 25) | The 2nd half (`Encashment`) goes into the body text. Harmless for search. |
| 2 | **`page` is where the section STARTS** | A long section from page 12 to 13: its 2nd chunk still says page 12 | Store the page of each chunk's first line instead |
| 3 | **Very small chunks** | `MIN_WORDS = 5` keeps short sections like a one-line rule | Try `MIN_WORDS = 15`, or merge a tiny section into the one before it, and **measure** with Step 7's `eval_retrieval.py` |
| 4 | **Counting words, not tokens** | The embedding model reads at most 512 **tokens**. Most chunks fit (average 128), but 6 tables full of times and amounts are longer (up to 566), so their last rows are left out of the search | Harmless for now. `MAX_WORDS = 160` makes every chunk fit (1,528 chunks). See Step 3.4 in `Step_3_Embeddings/EMBEDDINGS_V2_GUIDE.md` |
| 5 | **Parent–child retrieval** | A chunk with one table row may need the rows around it | Search small chunks, but give the LLM the whole section |
| 6 | **Excel files** | 3 workbooks are not ingested yet | Step 1 first, then the same chunker works (rows are lines) |

> **Play with the settings** (`MAX_WORDS = 100 / 300`, `MIN_WORDS = 15`), but remember the golden rule from Step 7: **measure → change ONE thing → measure again.**

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Chunking strategy** | The rule for **where** to cut text into chunks. |
| **Structure-based chunking** | Cutting at the document's own headings, so each chunk is one topic. |
| **Line packing** | Filling chunks with **whole** lines only; nothing is cut in the middle. |
| **Overlap** | Text repeated at the start of the next chunk, so nothing is lost at a cut. Here: the last line. |
| **Context header** | A first line on each chunk: document \| version \| section. |
| **Version label** | `current` (2026 rules), `archived` (old 2025 rules) or `reference`. Stored in the metadata. |
| **Regular expression (regex)** | A pattern for text, e.g. `^\d+\.\d+ [A-Z]` = "starts with a number like 4.5, a space and a capital letter". |
| **Tuple** | Two or more values kept together, like `(line, page)`. |
| **Semantic chunking** | Cutting where the **meaning** changes, found with embeddings. Useful when text has no headings. |
| **Parent–child retrieval** | Search small chunks, but give the LLM their bigger "parent" section. |
