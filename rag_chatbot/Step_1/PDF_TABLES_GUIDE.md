# Step 1 Upgrade: Handling Tables in PDFs

In Step 1 we read each PDF page with `page.get_text()`. That works well for normal paragraphs, but **tables lose their structure**: every cell becomes a separate line, and the **column names get separated from the values**.

In this upgrade we teach ingestion to **find tables** and turn every table row into a **self-describing line of text**. Then we re-run Steps 2 to 4 and **measure** the improvement.

---

## 0. How big is the problem?

I scanned all 9 PDFs:

| | Count |
|---|---|
| Tables found | **439** |
| Pages with at least one table | **184 of 258** (71%) |

So tables are **not a small detail** in this dataset: most pages have one.

### A real example: the leave-entitlement table (Leave_Policy.pdf, page 11)

**How it looks in the PDF:**

| Leave type | Annual entitlement | Credited / accrued | Carry forward | Encashable | Eligible roles |
|---|---|---|---|---|---|
| Casual Leave (CL) | 8 days | Pro-rata credit on 1 April or on joining | No - lapses on 31 March | No | All except Interns |
| Sick Leave (SL) | 8 days | Pro-rata credit on 1 April or on joining | Up to 30 days accumulated | No | All except Interns |
| Earned Leave (EL) | 18 days | 1.5 days per completed month | Up to 45 days | Up to 15 days a year; full balance at exit | Probation, Permanent, Contract |

**How Step 1 ingests it now** (after chunking joins the lines):

```
Leave type Annual entitlement Credited / accrued Carry forward Encashable Eligible roles Casual Leave (CL)
8 days Pro-rata credit on 1 April or on joining No - lapses on 31 March No All except Interns Sick Leave (SL)
8 days Pro-rata credit on 1 April or on joining Up to 30 days accumulated No All except Interns ...
```

Try to answer **"Is sick leave encashable?"** from that text. Which "No" belongs to *Encashable*? You can't tell, and neither can the search or the LLM. Even worse, chunking can put the **header row** in one chunk and the **data rows** in another, so the column names are lost completely.

---

## 1. The idea: one self-describing line per row

We turn every table row into a line that **repeats the column names**:

```
Leave type: Casual Leave (CL); Annual entitlement: 8 days; Credited / accrued: Pro-rata credit on 1 April or on joining; Carry forward: No - lapses on 31 March; Encashable: No; Eligible roles: All except Interns
Leave type: Sick Leave (SL); Annual entitlement: 8 days; Credited / accrued: Pro-rata credit on 1 April or on joining; Carry forward: Up to 30 days accumulated; Encashable: No; Eligible roles: All except Interns
```

Now **"Encashable: No"** is right next to **"Sick Leave (SL)"**, so every row makes sense **on its own**, even if chunking cuts the table in half.

> **Why not keep it as a Markdown table (`| a | b |`)?** LLMs read Markdown tables well, **but** our chunking (200 words) can still separate the header row from the data rows. A self-describing line can't lose its header, because the header is **inside** the line.

### Two kinds of tables

| Table shape | Example | How we write each row |
|---|---|---|
| **2 columns** (label + value) | Document Control: `Document ID` → `TN-HR-POL-002` | `Document ID: TN-HR-POL-002` |
| **3+ columns** (first row = header) | The leave table above | `Leave type: Casual Leave (CL); Annual entitlement: 8 days; ...` |

2-column tables are usually **label → value** lists with **no header row**, so each row simply becomes `label: value`.

---

## 2. Build it step by step

Add these cells to your **Step 1** notebook (`rag_chatbot/Step_1/`), or start a new notebook in the same folder. All the functions from Step 1 (`find_pdfs`, `get_category`, `is_junk_line`, `clean_page_text`, `is_contents_page`) **stay the same**.

### Step 2.1: Find the tables on one page

```python
import pymupdf
from pathlib import Path

DATA_FOLDER = Path("../../TechNova_Employee_Chatbot_Dataset/TechNova_Employee_Chatbot_Dataset")

pdf = pymupdf.open(DATA_FOLDER / "1_HR_Policies" / "Leave_Policy.pdf")
page = pdf[10]                                   # page 11 (Python counts from 0)

tables = page.find_tables().tables               # find every table on this page
print("Tables on this page:", len(tables))

table = tables[0]
rows = table.extract()                           # the table as a list of rows
print("Rows:", len(rows), "| Columns:", len(rows[0]))
for row in rows[:3]:
    print(row)
```

**You should see:**

```
Tables on this page: 1
Rows: 14 | Columns: 6
['Leave type', 'Annual\nentitlement', 'Credited / accrued', 'Carry forward', 'Encashable', 'Eligible roles']
['Casual Leave (CL)', '8 days', 'Pro-rata credit on 1\nApril or on joining', 'No - lapses on 31\nMarch', 'No', 'All except Interns']
['Sick Leave (SL)', '8 days', 'Pro-rata credit on 1\nApril or on joining', 'Up to 30 days\naccumulated', 'No', 'All except Interns']
```

- **`page.find_tables()`** looks at the lines and spacing on the page and finds table-shaped areas.
- **`table.extract()`** gives the table as a **list of rows**, and each row is a **list of cells**. The structure is kept! ✅
- Notice the **`\n` inside cells** (`'Annual\nentitlement'`): the text was wrapped onto two lines inside the cell. We'll clean that up next.

> ⏱️ **`find_tables()` is slow**: about 1 to 2 seconds per page. For all 9 PDFs, ingestion now takes **about 5 to 6 minutes** instead of a few seconds. That's fine, because ingestion only runs **once** per data change.

### Step 2.2: Turn a table into self-describing lines

```python
def clean_cell(cell):
    if cell is None:                     # empty cells come back as None
        return ""
    return " ".join(cell.split())        # "Annual\nentitlement" -> "Annual entitlement"


def table_to_text(rows):
    rows = [[clean_cell(c) for c in row] for row in rows]
    rows = [row for row in rows if any(row)]          # drop completely empty rows
    if not rows:
        return ""

    lines = []
    if len(rows[0]) == 2:
        # 2 columns = label + value -> "label: value"
        for left, right in rows:
            lines.append(f"{left}: {right}")
    else:
        # 3+ columns -> first row is the header
        header = rows[0]
        for row in rows[1:]:
            parts = []
            for name, value in zip(header, row):       # pair each column name with its value
                if value != "":
                    parts.append(f"{name}: {value}")
            lines.append("; ".join(parts))
    return "\n".join(lines)


print(table_to_text(rows))
```

- **`" ".join(cell.split())`** is the same trick as in Step 2: split on any whitespace (including `\n`), then glue back with single spaces.
- **`zip(header, row)`** pairs each column name with the value in the same position: `("Leave type", "Casual Leave (CL)")`, `("Annual entitlement", "8 days")`, …
- **Empty cells are skipped**, so we don't write things like `Encashable: ;`.

**You should see:**

```
Leave type: Casual Leave (CL); Annual entitlement: 8 days; Credited / accrued: Pro-rata credit on 1 April or on joining; Carry forward: No - lapses on 31 March; Encashable: No; Eligible roles: All except Interns
Leave type: Sick Leave (SL); Annual entitlement: 8 days; ...
```

### Step 2.3: Don't read the table twice

`page.get_text()` **still** returns the table's text as loose lines. If we use it **and** add our table lines, every table appears **twice**: once messy, once clean. So we read the page **in blocks** and **skip blocks that are inside a table**.

```python
blocks = page.get_text("blocks")
print(blocks[0])
```

```
(56.7, 29.5, 538.6, 37.3, 'TechNova Solutions Pvt. Ltd.  |  Leave Policy\nTN-HR-POL-002  |  v4.0  |  Effective 1 April 2026\n', 0, 0)
```

Each block is a **paragraph-sized piece** of the page with its **position**:
`(x0, y0, x1, y1, text, ...)`, the box's left, **top**, right and bottom edges, then the text.

A table also has a box: `table.bbox` = `(x0, y0, x1, y1)`. So we check: **is the centre of this block inside a table's box?**

```python
def is_inside(block_box, table_box):
    x0, y0, x1, y1 = block_box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2          # centre point of the block
    tx0, ty0, tx1, ty1 = table_box
    return tx0 <= cx <= tx1 and ty0 <= cy <= ty1
```

> **Why the centre point?** Block edges can stick out of the table by a tiny bit. The centre is a more reliable test of "this block belongs to the table".

### Step 2.4: Put everything back in reading order

A page can have **text, then a table, then more text**. We want to keep that order. Since every piece has a **top position (`y0`)**, we can just **sort by it**:

```python
def read_page(page):
    tables = page.find_tables().tables
    table_boxes = [t.bbox for t in tables]

    pieces = []                                          # list of (top_position, text)

    # 1. each table becomes ONE piece, placed at the table's top
    for table in tables:
        pieces.append((table.bbox[1], table_to_text(table.extract())))

    # 2. normal text blocks, skipping the ones inside a table
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[0], block[1], block[2], block[3], block[4]
        if any(is_inside((x0, y0, x1, y1), box) for box in table_boxes):
            continue
        pieces.append((y0, text))

    # 3. sort top-to-bottom, then join
    pieces.sort(key=lambda p: p[0])
    text = "\n".join(text for y, text in pieces)
    return clean_page_text(text)                         # same header cleaning as Step 1
```

- **`table.bbox[1]`** is the **top** (`y0`) of the table.
- **`pieces.sort(key=lambda p: p[0])`** sorts by the first item of each pair, the top position. `lambda p: p[0]` is a tiny one-line function meaning "given `p`, use `p[0]`".
- At the end we use **`clean_page_text`** from Step 1, so the repeating header lines are still removed.

**Try it:**

```python
print(read_page(pdf[10])[:800])     # page 11
print(read_page(pdf[6])[:500])      # page 7: Document Control (2-column table)
```

**You should see** the leave table as self-describing lines, and the Document Control table as:

```
Document Control
Document ID: TN-HR-POL-002
Title: Leave Policy
Category: HR Policies
Current version: 4.0 - effective 1 April 2026
...
```

### Step 2.5: Use `read_page` in `read_pdf`

The **only** change in `read_pdf` is one line: use `read_page(page)` instead of `clean_page_text(raw_text)`.

```python
def read_pdf(pdf_path):
    records = []
    pdf = pymupdf.open(pdf_path)

    for page in pdf:
        if is_contents_page(page.get_text()):
            continue                          # skip Table of Contents (same as before)

        text = read_page(page)                # ◄── NEW: table-aware reading
        if text == "":
            continue

        records.append({
            "text": text,
            "metadata": {
                "source": pdf_path.name,
                "category": get_category(pdf_path.parent.name),
                "page": page.number + 1,
            },
        })

    pdf.close()
    return records
```

### Step 2.6: Save the result to `pages.jsonl` (don't skip this!)

Steps 2.1 to 2.5 only **define** the new functions. Nothing is written to disk yet. So `output/pages.jsonl` still holds the **old** text until you run this cell.

Run it **right after** the Step 2.5 cell:

```python
import json

pdf_files = sorted(DATA_FOLDER.rglob("*.pdf"))

all_records = []
for pdf_path in pdf_files:
    records = read_pdf(pdf_path)                  # the NEW table-aware read_pdf from Step 2.5
    print(f"{pdf_path.name:<35} -> {len(records)} pages kept", flush=True)
    all_records.extend(records)

OUTPUT_FILE = Path("output") / "pages.jsonl"
OUTPUT_FILE.parent.mkdir(exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record in all_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Total pages saved:", len(all_records))
```

It takes **about 5½ minutes** (because of `find_tables()`). `flush=True` makes each file name appear as soon as it's done, so you can see it working.

**Check that the tables were really saved:**

```python
page_11 = [r for r in all_records if r["metadata"]["source"] == "Leave_Policy.pdf" and r["metadata"]["page"] == 11][0]
print("Tables saved as rows?", "Leave type: Casual Leave (CL)" in page_11["text"])
```

**You should see:** `Total pages saved: 230` and `Tables saved as rows? True`.

> ⚠️ **Run this cell BEFORE your DOCX cells.** The DOCX guide defines its own `clean_cell` and `table_to_text` with the **same names**. If those cells ran last, Python uses the DOCX versions, and the DOCX `clean_cell` can't handle the empty (`None`) cells that PDF tables have. If that happened, simply re-run the cells of Steps 2.2 to 2.5 first, then this one.

---

## 3. The complete updated file

Save it as `rag_chatbot/Step_1/simple_ingestion_tables.py`, or use the cells above.

```python
"""
SIMPLE PDF INGESTION, WITH TABLES
---------------------------------
Same as Step 1, plus:
- find tables on each page (page.find_tables)
- write every table row as a self-describing line: "Column: value; Column: value"
- skip the table's loose text, so nothing is read twice
- keep the page's reading order (sort pieces top-to-bottom)
"""
import json
from pathlib import Path

import pymupdf


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                       # rag_chatbot/Step_1
DATA_FOLDER = THIS_FOLDER.parent.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
OUTPUT_FOLDER = THIS_FOLDER / "output"
OUTPUT_FILE = OUTPUT_FOLDER / "pages.jsonl"


# ---------------------------------------------------------------
# Same helpers as Step 1
# ---------------------------------------------------------------
def find_pdfs(folder):
    return sorted(folder.rglob("*.pdf"))


def get_category(folder_name):
    parts = folder_name.split("_", 1)
    return parts[1].replace("_", " ")


def is_junk_line(line):
    if line.startswith("TechNova Solutions Pvt. Ltd."):
        return True
    if line.startswith("TN-") and "|" in line:
        return True
    if line.startswith("Internal. Uncontrolled"):
        return True
    if line.startswith("Page ") and line[5:].isdigit():
        return True
    return False


def clean_page_text(text):
    good_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line == "" or is_junk_line(line):
            continue
        good_lines.append(line)
    return "\n".join(good_lines)


def is_contents_page(text):
    return text.count(" .  .  .") >= 5


# ---------------------------------------------------------------
# NEW: tables -> self-describing lines
# ---------------------------------------------------------------
def clean_cell(cell):
    if cell is None:
        return ""
    return " ".join(cell.split())


def table_to_text(rows):
    rows = [[clean_cell(c) for c in row] for row in rows]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""

    lines = []
    if len(rows[0]) == 2:
        for left, right in rows:
            lines.append(f"{left}: {right}")
    else:
        header = rows[0]
        for row in rows[1:]:
            parts = []
            for name, value in zip(header, row):
                if value != "":
                    parts.append(f"{name}: {value}")
            lines.append("; ".join(parts))
    return "\n".join(lines)


def is_inside(block_box, table_box):
    x0, y0, x1, y1 = block_box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tx0, ty0, tx1, ty1 = table_box
    return tx0 <= cx <= tx1 and ty0 <= cy <= ty1


def read_page(page):
    tables = page.find_tables().tables
    table_boxes = [t.bbox for t in tables]

    pieces = []
    for table in tables:
        pieces.append((table.bbox[1], table_to_text(table.extract())))

    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[0], block[1], block[2], block[3], block[4]
        if any(is_inside((x0, y0, x1, y1), box) for box in table_boxes):
            continue
        pieces.append((y0, text))

    pieces.sort(key=lambda p: p[0])
    text = "\n".join(text for y, text in pieces)
    return clean_page_text(text)


# ---------------------------------------------------------------
# Read one PDF
# ---------------------------------------------------------------
def read_pdf(pdf_path):
    records = []
    pdf = pymupdf.open(pdf_path)

    for page in pdf:
        if is_contents_page(page.get_text()):
            continue

        text = read_page(page)
        if text == "":
            continue

        records.append({
            "text": text,
            "metadata": {
                "source": pdf_path.name,
                "category": get_category(pdf_path.parent.name),
                "page": page.number + 1,
            },
        })

    pdf.close()
    return records


# ---------------------------------------------------------------
# Run everything and save
# ---------------------------------------------------------------
def main():
    pdf_files = find_pdfs(DATA_FOLDER)
    print(f"Found {len(pdf_files)} PDF files (this takes about 5 minutes)\n")

    all_records = []
    for pdf_path in pdf_files:
        records = read_pdf(pdf_path)
        print(f"{pdf_path.name:<35} -> {len(records)} pages kept", flush=True)
        all_records.extend(records)

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nTotal pages saved: {len(all_records)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

- **`flush=True`** makes each line appear **immediately**. Without it, Python may hold the text back until the end, and during a 5-minute run you'd see nothing.

### How to run it

```bash
cd rag_chatbot\Step_1
..\..\ragenv\Scripts\python.exe simple_ingestion_tables.py
```

**Real result on your data** (measured: **about 5½ minutes**):

```
Employee_Handbook.pdf               -> 43 pages kept
Leave_Policy.pdf                    -> 44 pages kept
...
Total pages saved: 230
```

Still 230 pages, but now with **411 tables** converted (the other 28 of the 439 were on the skipped Contents pages).

---

## 4. Re-run Steps 2, 3 and 4 (in order!)

Ingestion is the **start of the pipeline**. When `pages.jsonl` changes, everything **after** it is out of date:

```
Step 1 (new pages.jsonl) ──► Step 2 chunks ──► Step 3 embeddings ──► Step 4 database
         changed                must re-run       must re-run          must re-run
```

1. **Step 2 (chunking):** run your notebook again → **475 chunks** (was 419: table rows repeat their column names, so there's a bit more text)
2. **Step 3 (embeddings):** run again (about a minute)
3. **Step 4 (vector database):** run again. It **deletes and re-creates** the collection, so the old chunks are removed ✅
4. **Steps 5 and 6** need **no changes**. They read whatever is in the database.

> ⚠️ **If you skip a step,** the database still holds the **old** chunks, and you'll think the upgrade "didn't work".

---

## 5. Measure: did it help?

### Test 1: questions whose answer is inside a table

I checked whether the answer text was in the retriever's **top 4** chunks, before and after:

| Question | Before (no tables) | After (tables) |
|---|---|---|
| Can I carry forward my casual leave to next year? | ❌ not in top 4 | ✅ rank 1 |
| Is sick leave encashable? | ❌ not in top 4 | ✅ rank 2 |
| How many days of earned leave can I encash every year? | ✅ rank 3 | ✅ rank 3 |
| How many days of paternity leave do I get? | ✅ rank 1 | ✅ rank 1 |
| How many days of bereavement leave do I get? | ✅ rank 1 | ✅ rank 1 |
| What is the approval time for a PF transfer claim? | ✅ rank 1 | ✅ rank 1 |
| Which grade is a Vice President? | ✅ rank 1 | ✅ rank 1 |
| **Total** | **5 / 7** | **7 / 7** ✅ |

The two questions that were fixed are exactly the ones that need **the column name** ("Carry forward", "Encashable") to find and understand the answer.

You can add these to your Step 5 test like this:

```python
table_tests = [
    ("Can I carry forward my casual leave to next year?",     "lapses on 31 March"),
    ("Is sick leave encashable?",                             "Sick Leave (SL)"),
    ("How many days of earned leave can I encash every year?", "15 days"),
    ("How many days of paternity leave do I get?",            "10 working days"),
    ("How many days of bereavement leave do I get?",          "5 working days"),
    ("What is the approval time for a PF transfer claim?",    "7 working days"),
    ("Which grade is a Vice President?",                      "G9"),
]

found_count = 0
for question, expected_text in table_tests:
    found = retrieve(question)
    texts = [chunk["text"] for chunk in found]
    if any(expected_text in t for t in texts):
        found_count += 1
        print("✅", question)
    else:
        print("❌", question)

print(f"\nAnswer text found in top {TOP_K}: {found_count} / {len(table_tests)}")
```

> This test checks the **text** inside the chunks, not just the file name. That's stricter than the Step 5 test.

### Test 2: did anything get worse?

Always check that an improvement doesn't **break** what already worked:

| Check | Before | After |
|---|---|---|
| Your 10 Step 5 test questions (right file in top 4) | 9 / 10 | 9 / 10 ✅ unchanged |
| "Capital of France" best score | 0.460 | 0.456 ✅ still below 0.60 |
| "Chocolate cake" best score | 0.540 | 0.527 ✅ still below 0.60 |

So **`MIN_SCORE = 0.60` still works**, and nothing else needs to change.

### Test 3: the answer test (Step 6)

Run your **answer test** from Step 6 again, and add a table question to it:

```python
("Can I carry forward my casual leave to next year?", "31 March"),
```

---

## 6. What this version still does NOT handle

| Issue | Example from your data | How common | Fix later |
|---|---|---|---|
| **Words split inside cells** | `Memb er` instead of `Member`, `TN-PAY-DAT-00 1` | A few cells | Only when the PDF itself breaks the word mid-cell. Usually harmless for search |
| **Tables continuing on the next page** | The second part has no header row, so its first data row is used as the header | Rare: I found **1** suspicious table in all 9 PDFs | Remember the last header and reuse it |
| **Side-by-side label/value tables** (4 columns: label, value, label, value) | A payslip block in Payroll_Guidelines.pdf, page 19 | Rare | Detect and split into two 2-column tables |
| **Slow ingestion** | About 5½ minutes for 258 pages | Always | Only re-run when the documents change |
| **Tables saved as images** | (None in our PDFs) | — | Would need OCR |

> **A nice side effect:** version-comparison tables now read like `Area: AI tools; Version 3.0 (2025): General ban on external tools; Version 4.0 (2026): Approved assistant only`. That helps the LLM tell **old vs new rules** apart, which is the next improvement on our list.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **`find_tables()`** | PyMuPDF function that detects table-shaped areas on a page. |
| **`extract()`** | Gets a table as a list of rows, each row a list of cells. |
| **`bbox`** | "Bounding box": the rectangle `(x0, y0, x1, y1)` around a table or text block. |
| **Block** | A paragraph-sized piece of text from `get_text("blocks")`, with its position. |
| **`y0`** | The **top** edge of a box. Smaller `y0` = higher up on the page. |
| **Self-describing row** | A table row written as `Column: value; Column: value`, so it makes sense alone. |
| **Reading order** | The top-to-bottom order a human reads a page in. |
| **Regression** | When an improvement accidentally makes something else **worse**. Always test for it. |
