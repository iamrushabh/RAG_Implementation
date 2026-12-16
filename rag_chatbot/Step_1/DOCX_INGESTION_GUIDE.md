# DOCX Ingestion: A Step-by-Step Beginner Guide

This guide shows how to build the **ingestion** step for the **Word (DOCX) files** in our dataset, **including their tables**.

It follows the same path as the PDF guides (`PDF_INGESTION_GUIDE.md` and `PDF_TABLES_GUIDE.md`). Read those first: many ideas here are the same, and some functions are reused almost unchanged.

> **Good news:** DOCX is **easier** than PDF. A Word file already knows which text is a heading, which is a paragraph, and which is a table. With PDFs we had to *guess* all of that.

---

## 0. What are we doing?

The same job as before, only for a different file type:

> Open every DOCX, pull out the text **and the tables**, attach a "label" (metadata) saying where the text came from, and save it to a file.

```
 DOCX files  ──►  1. INGESTION  ──►  2. CHUNKING  ──►  3. EMBEDDING  ──►  4. VECTOR DATABASE
                 (this guide)
```

### PDF vs DOCX: what is different?

| | PDF (what you already did) | DOCX (this guide) |
|---|---|---|
| Library | `pymupdf` | `python-docx` (`import docx`) |
| Repeating header on every page | Mixed into the page text, so we had to **remove** it | Stored **separately**, so we never see it 🎉 |
| Tables | We had to **find** them (`find_tables()`) and avoid reading them twice | They are **real tables**: rows and cells come ready |
| Headings | Look like normal text | Marked with a style: `Heading 1`, `Heading 2` |
| Pages | Every page has a number | **No pages!** Word decides pages only when it prints |
| One record = | one **page** | one **section** (one `Heading 1`) |

---

## 1. First, LOOK at your data (no code yet)

There are **6 DOCX files**, one in each folder:

```
TechNova_Employee_Chatbot_Dataset/
├── 1_HR_Policies/
│   └── Work_From_Home_Policy.docx           ◄── DOCX
├── 2_Payroll_and_Compensation/
│   └── Bonus_Increment_Policy.docx          ◄── DOCX
├── 3_Attendance_and_Working_Hours/
│   └── Shift_Management_Policy.docx         ◄── DOCX
├── 4_Employee_Benefits/
│   └── Medical_Reimbursement_Policy.docx    ◄── DOCX
├── 5_IT_and_Technical_Support/
│   └── Laptop_and_Asset_Policy.docx         ◄── DOCX
└── 6_Resignation_and_Exit_Management/
    └── Notice_Period_Policy.docx            ◄── DOCX
```

**6 files, about 2,480 paragraphs and 253 tables in total.**

### What I noticed after opening the DOCX files

| Observation | What it means for our code |
|---|---|
| Files are spread across **6 folders** | Search **all subfolders** (same as PDF) |
| The **folder name** is the topic (`1_HR_Policies`) | Same `get_category()` as PDF |
| The header `TechNova Solutions Pvt. Ltd. \| ...` and footer `Page N` are in Word's **header/footer area** | They are **not** in the body text, so **no cleaning needed** |
| Many paragraphs are **empty** (used as spacing) | Skip empty paragraphs |
| Headings use the styles **`Heading 1`** (`4. Eligibility`) and **`Heading 2`** (`4.1 Roles ...`) | We can split the document into **sections** by `Heading 1` |
| There is a **`Contents`** section (a `Heading 1` called `Contents`) | Skip that section; it has no answers |
| **Every file has many tables** (50 in the WFH policy alone) | We must keep table structure (same idea as the PDF tables guide) |
| Some tables have **only 1 cell**, like `Tip: Cancel by 09:00 ...` or `Note: ...` | Handle 1-column tables too, or this text gets lost |

> **Lesson (again):** 10 minutes looking at the data saves hours of debugging.

---

## 2. Decide what the OUTPUT should look like

For DOCX we save **one record per section** (everything between one `Heading 1` and the next):

```json
{
  "text": "2. Notice Period by Grade and Category\nVersion 4.0 applies to resignations ...\nGrade / category: Notice (calendar days)\nIntern: 7\nProbation: 30\n...",
  "metadata": {
    "source": "Notice_Period_Policy.docx",
    "category": "Resignation and Exit Management",
    "section": "2. Notice Period by Grade and Category",
    "section_number": 5
  }
}
```

**Why sections instead of pages?** A DOCX file has **no page numbers** inside it, so we can't use pages. But it has clear **headings**, and a section is an even better unit: one section = one topic. The chatbot can then cite *"Source: Notice_Period_Policy.docx, section 2. Notice Period by Grade and Category"*.

- **`section`**: the heading text, used for citations.
- **`section_number`**: the position of the section in the file (1, 2, 3, ...). We use it later to make **short, unique chunk IDs** (see section 7).

We save everything to **`output/docx_sections.jsonl`**, next to the PDF output (`output/pages.jsonl`).

---

## 3. Install the DOCX library

We use **python-docx**. In code we write `import docx`.

Install it **inside the project's virtual environment (`ragenv`)**:

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install python-docx
```

> ⚠️ **Never run `pip install docx`**. Same trap as `fitz`: on PyPI, `docx` is an **old, different** package that fails on Python 3.
> The package name is **`python-docx`**, but the import name is **`docx`**.

> ⚠️ **Old `.doc` files (Word 97–2003) do not work** with python-docx. Only `.docx`. All our files are `.docx`, so we are fine.

---

## 4. Build it step by step

Do each step on its own, run it, and **look at the output** before moving on. If you work in a notebook inside `rag_chatbot/Step_1/`, use `"../../"` in the path, the same as your PDF notebook.

### Step 4.1: Find all the DOCX files in all the folders

```python
from pathlib import Path

# The notebook is in rag_chatbot/Step_1, so we go up TWO folders ("../../")
DATA_FOLDER = Path("../../TechNova_Employee_Chatbot_Dataset/TechNova_Employee_Chatbot_Dataset")

print("Folder exists?", DATA_FOLDER.exists())

docx_files = sorted(DATA_FOLDER.rglob("*.docx"))
print("DOCX files found:", len(docx_files))

for docx_path in docx_files:
    print(docx_path)
```

This is exactly the PDF code with `"*.pdf"` changed to `"*.docx"`.

**You should see 6 paths.** If you see 0, the path is wrong (check with `print(DATA_FOLDER.resolve())`).

> ⚠️ **Seeing a file whose name starts with `~$`?** That is a temporary lock file Word creates while the document is **open**. Close Word and run again.

### Step 4.2: Read the paragraphs of ONE DOCX

```python
import docx

document = docx.Document(docx_files[0])

print("Paragraphs:", len(document.paragraphs))
print("Tables:", len(document.tables))

for para in document.paragraphs[:12]:
    print(para.style.name, "|", para.text)
```

- `docx.Document(path)` opens the file.
- `document.paragraphs` is a **list of paragraphs**.
- `para.text` is the text; `para.style.name` is its style (`Normal`, `Heading 1`, ...).

**You should see:**

```
Paragraphs: 678
Tables: 50
Normal | TECHNOVA SOLUTIONS PVT. LTD.
Normal | HR Policies
Normal |
Normal |
Normal |
Normal |
Normal | Work From Home and Hybrid Working Policy
Normal | Document ID TN-HR-POL-003  |  Version 4.0  |  Effective 1 April 2026
Normal |
...
```

Notice the **empty paragraphs**. We will skip them.

### Step 4.3: Read ONE table

```python
table = document.tables[4]

print("Rows:", len(table.rows), "| Columns:", len(table.columns))
for row in table.rows[:3]:
    print([cell.text for cell in row.cells])
```

**You should see:**

```
Rows: 9 | Columns: 3
['Group', 'Eligible for regular WFH?', 'Conditions']
['Permanent employees', 'Yes', 'Role suitable for remote work; not on a performance improvement plan (PIP)']
['Probation employees', 'After the first 3 months', 'Permitted after the first 3 months of probation with manager approval']
```

- `table.rows` gives the rows, `row.cells` gives the cells, and `cell.text` gives the text.
- The structure is **already there**. No `find_tables()`, no boxes, no positions. ✅

### Step 4.4: The problem: paragraphs and tables are in SEPARATE lists

`document.paragraphs` has **only** paragraphs, and `document.tables` has **only** tables. If we read them separately, we lose **where** each table was. A table about *Eligibility* would end up far away from its heading `4. Eligibility`.

The fix: **`document.iter_inner_content()`** goes through the document **in reading order** and gives us paragraphs **and** tables, mixed, exactly as they appear.

```python
from docx.table import Table

items = list(document.iter_inner_content())

for item in items[205:212]:
    if isinstance(item, Table):
        print("TABLE     |", len(item.rows), "rows x", len(item.columns), "columns")
    else:
        print("PARAGRAPH |", item.style.name, "|", item.text[:60])
```

**You should see:**

```
PARAGRAPH | Heading 1 | 4. Eligibility
TABLE     | 9 rows x 3 columns
PARAGRAPH | Normal |
PARAGRAPH | Heading 2 | 4.1 Roles that are not remote-capable
PARAGRAPH | Normal | A role is not remote-capable if its main duties require hand
PARAGRAPH | Heading 1 | 5. Requesting and Recording WFH
PARAGRAPH | Normal | Regular WFH days within the weekly quota do not need individ
```

The table sits right under its heading. 

- `isinstance(item, Table)` asks: *"Is this item a table?"* If not, it is a paragraph.

> ⚠️ **`AttributeError: 'Document' object has no attribute 'iter_inner_content'`?** Your python-docx is too old. You need **version 1.0 or newer**: `ragenv\Scripts\python.exe -m pip install -U python-docx`, then restart the kernel.

### Step 4.5: Get the category from the folder name

Exactly the same function as in the PDF guide:

```python
def get_category(folder_name):
    parts = folder_name.split("_", 1)      # "1_HR_Policies" -> ["1", "HR_Policies"]
    return parts[1].replace("_", " ")      # "HR_Policies"   -> "HR Policies"
```

### Step 4.6: Turn a table into self-describing lines

This is the **same idea** as in `PDF_TABLES_GUIDE.md`: every row becomes a line that **repeats the column names**, so each row makes sense on its own.

We split it into two small functions:

1. `table_to_rows(table)`: **new**, turns a Word table into a list of rows (like `table.extract()` did for PDFs).
2. `table_to_text(rows)`: **the same function as in the PDF tables guide**, plus one small addition for 1-column tables.

```python
def clean_cell(text):
    return " ".join(text.split())        # "Annual\nentitlement" -> "Annual entitlement"


def table_to_rows(table):
    rows = []
    for row in table.rows:
        cells = [clean_cell(cell.text) for cell in row.cells]
        rows.append(cells)
    return rows


def table_to_text(rows):
    rows = [row for row in rows if any(row)]          # drop completely empty rows
    if not rows:
        return ""

    lines = []
    if len(rows[0]) == 1:
        # NEW: 1 column = a "Tip:" or "Note:" box -> keep the text as it is
        for row in rows:
            lines.append(row[0])
    elif len(rows[0]) == 2:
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


print(table_to_text(table_to_rows(document.tables[4])))
```

**You should see:**

```
Group: Permanent employees; Eligible for regular WFH?: Yes; Conditions: Role suitable for remote work; not on a performance improvement plan (PIP)
Group: Probation employees; Eligible for regular WFH?: After the first 3 months; Conditions: Permitted after the first 3 months of probation with manager approval
...
```

> **Why the 1-column addition?** Without it, a 1-cell table like `Tip: Cancel by 09:00 if you will not use the desk.` goes into the "3+ columns" branch. Its only row is treated as the **header**, there are **no data rows**, and the tip **disappears** without any error.

### Step 4.7: Group the text into sections (by `Heading 1`)

Now we walk through the document once. Think of it like filling boxes:

- Start with a box called `"Cover page"` (the text before the first heading).
- Every time we meet a **`Heading 1`**, we **close** the current box and **open a new one** with the heading as its title.
- Everything else (normal paragraphs, `Heading 2`, bullets, tables) goes **into the current box**.

```python
def split_into_sections(document):
    sections = []
    current = {"title": "Cover page", "lines": []}      # the first box

    for item in document.iter_inner_content():

        # 1. a table -> self-describing lines, added to the current box
        if isinstance(item, Table):
            text = table_to_text(table_to_rows(item))
            if text != "":
                current["lines"].append(text)
            continue

        # 2. a paragraph
        text = item.text.strip()
        if text == "":
            continue                                    # skip empty paragraphs

        if item.style.name == "Heading 1":
            sections.append(current)                    # close the old box
            current = {"title": text, "lines": []}      # open a new box
        else:
            current["lines"].append(text)               # add to the current box

    sections.append(current)                            # don't forget the LAST box
    return sections


sections = split_into_sections(document)
print("Sections:", len(sections))
for section in sections[:5]:
    print(section["title"], "->", len(section["lines"]), "lines")
```

**You should see:**

```
Sections: 39
Cover page -> 6 lines
Contents -> 140 lines
Document Control -> 8 lines
1. Quick Reference Card -> 1 lines
2. Purpose, Scope and Principles -> 9 lines
```

> **Why is "1. Quick Reference Card" only 1 line?** Its content is one big table, and `table_to_text()` returns the whole table as **one** string (with `\n` inside). So it counts as 1 item in the list, but it holds many rows.

> **Note:** `Heading 2` lines (`4.1 Roles ...`) stay **inside** the text. They are useful: they tell the reader (and the LLM) what each part is about.

### Step 4.8: Put it together for ONE DOCX

Now turn the sections into records. Two simple rules:

- Skip the section called **`Contents`** (just a list of headings, no answers).
- Skip sections with **no lines** (a heading with nothing under it).

```python
def read_docx(docx_path):
    document = docx.Document(docx_path)
    sections = split_into_sections(document)

    records = []
    for number, section in enumerate(sections, start=1):
        if section["title"] == "Contents":
            continue                                    # skip Table of Contents
        if not section["lines"]:
            continue                                    # skip empty sections

        record = {
            "text": section["title"] + "\n" + "\n".join(section["lines"]),
            "metadata": {
                "source": docx_path.name,                        # "Notice_Period_Policy.docx"
                "category": get_category(docx_path.parent.name), # "Resignation and Exit Management"
                "section": section["title"],                     # "2. Notice Period by ..."
                "section_number": number,                        # 5
            },
        }
        records.append(record)

    return records
```

- `enumerate(sections, start=1)` gives us a counter **and** the section, so we get `section_number` for free.
- We put the **title at the top of the text** too. That way the search also "sees" the heading words (`Notice Period by Grade`), which helps it find the right section.

### Step 4.9: Run it for ALL DOCX files and save the result

```python
import json

all_records = []
for docx_path in docx_files:
    records = read_docx(docx_path)
    print(f"{docx_path.name:<35} -> {len(records)} sections kept")
    all_records.extend(records)

OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)
OUTPUT_FILE = OUTPUT_FOLDER / "docx_sections.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record in all_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Total sections saved:", len(all_records))
print("Saved to:", OUTPUT_FILE.resolve())
```

Same as the PDF version. Only the output file name changed, so the PDF output (`pages.jsonl`) is **not overwritten**.

---

## 5. The complete simple file

Here are all the steps together in one file. Save it as **`rag_chatbot/Step_1/simple_docx_ingestion.py`**.

> This is a **new** file. It does not touch your PDF code or `pages.jsonl`.

```python
"""
SIMPLE DOCX INGESTION
---------------------
1. Find every DOCX in every folder of the dataset
2. Read paragraphs AND tables in reading order
3. Turn every table into self-describing lines
4. Group the text into sections (one section = one "Heading 1")
5. Skip the Contents section and empty sections
6. Attach metadata (file name, category, section name, section number)
7. Save everything to output/docx_sections.jsonl (one JSON record per line)
"""
import json
from pathlib import Path

import docx                      # the library that reads DOCX files (pip install python-docx)
from docx.table import Table     # used to check "is this item a table?"


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent      # the rag_chatbot/Step_1 folder
DATA_FOLDER = THIS_FOLDER.parent.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
OUTPUT_FILE = THIS_FOLDER / "output" / "docx_sections.jsonl"


# ---------------------------------------------------------------
# Step A: find every DOCX in every folder
# ---------------------------------------------------------------
def find_docx_files(folder):
    return sorted(folder.rglob("*.docx"))


# ---------------------------------------------------------------
# Step B: folder name -> category   ("1_HR_Policies" -> "HR Policies")
# ---------------------------------------------------------------
def get_category(folder_name):
    parts = folder_name.split("_", 1)
    return parts[1].replace("_", " ")


# ---------------------------------------------------------------
# Step C: table -> self-describing lines
# ---------------------------------------------------------------
def clean_cell(text):
    return " ".join(text.split())


def table_to_rows(table):
    rows = []
    for row in table.rows:
        cells = [clean_cell(cell.text) for cell in row.cells]
        rows.append(cells)
    return rows


def table_to_text(rows):
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""

    lines = []
    if len(rows[0]) == 1:                    # "Tip:" / "Note:" box
        for row in rows:
            lines.append(row[0])
    elif len(rows[0]) == 2:                  # label + value
        for left, right in rows:
            lines.append(f"{left}: {right}")
    else:                                    # first row is the header
        header = rows[0]
        for row in rows[1:]:
            parts = []
            for name, value in zip(header, row):
                if value != "":
                    parts.append(f"{name}: {value}")
            lines.append("; ".join(parts))
    return "\n".join(lines)


# ---------------------------------------------------------------
# Step D: walk through the document and group it into sections
# ---------------------------------------------------------------
def split_into_sections(document):
    sections = []
    current = {"title": "Cover page", "lines": []}

    for item in document.iter_inner_content():
        if isinstance(item, Table):
            text = table_to_text(table_to_rows(item))
            if text != "":
                current["lines"].append(text)
            continue

        text = item.text.strip()
        if text == "":
            continue

        if item.style.name == "Heading 1":
            sections.append(current)
            current = {"title": text, "lines": []}
        else:
            current["lines"].append(text)

    sections.append(current)
    return sections


# ---------------------------------------------------------------
# Step E: read ONE docx -> list of section records
# ---------------------------------------------------------------
def read_docx(docx_path):
    document = docx.Document(docx_path)
    sections = split_into_sections(document)

    records = []
    for number, section in enumerate(sections, start=1):
        if section["title"] == "Contents":
            continue
        if not section["lines"]:
            continue

        record = {
            "text": section["title"] + "\n" + "\n".join(section["lines"]),
            "metadata": {
                "source": docx_path.name,
                "category": get_category(docx_path.parent.name),
                "section": section["title"],
                "section_number": number,
            },
        }
        records.append(record)

    return records


# ---------------------------------------------------------------
# Step F: run everything and save the result
# ---------------------------------------------------------------
def main():
    docx_files = find_docx_files(DATA_FOLDER)
    print(f"Found {len(docx_files)} DOCX files\n")

    all_records = []
    for docx_path in docx_files:
        records = read_docx(docx_path)
        print(f"{docx_path.name:<35} -> {len(records)} sections kept")
        all_records.extend(records)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)   # create the output folder if it is missing
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nTotal sections saved: {len(all_records)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### How to run it

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe rag_chatbot\Step_1\simple_docx_ingestion.py
```

### What you should see

I ran this code on our dataset, and this is the real output:

```
Found 6 DOCX files

Work_From_Home_Policy.docx          -> 38 sections kept
Bonus_Increment_Policy.docx         -> 49 sections kept
Shift_Management_Policy.docx        -> 44 sections kept
Medical_Reimbursement_Policy.docx   -> 30 sections kept
Laptop_and_Asset_Policy.docx        -> 30 sections kept
Notice_Period_Policy.docx           -> 28 sections kept

Total sections saved: 219
Saved to: ...\rag_chatbot\Step_1\output\docx_sections.jsonl
```

It runs in **about 3 seconds**. Much faster than PDF tables (5 to 6 minutes), because python-docx does not have to *find* tables. They are already marked in the file.

---

## 6. Always CHECK the output

```python
import json

with open("output/docx_sections.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

print("Total records:", len(records))

for record in records:
    if record["metadata"]["section"].startswith("2. Notice Period"):
        print(record["metadata"])
        print(record["text"][:500])
```

**You should see:**

```
Total records: 219
{'source': 'Notice_Period_Policy.docx', 'category': 'Resignation and Exit Management', 'section': '2. Notice Period by Grade and Category', 'section_number': 5}
2. Notice Period by Grade and Category
Version 4.0 applies to resignations submitted on or after 1 April 2026. The same notice applies when the company ends employment (or pay in lieu).
Grade / category: Notice (calendar days)
Intern: 7
Probation: 30
Contract: 30
G1: 45
...
```

Now **"What is the notice period for G3?"** has a clear answer in the text: `G3: 60`.

**Checklist:**

- [ ] Are there 6 different `source` file names?
- [ ] Do the `category` values look right (no `1_`, no underscores)?
- [ ] Is there **no** record with `section` = `Contents`?
- [ ] Do table rows look like `Column: value; Column: value`?
- [ ] Is the `Tip:` / `Note:` text still there? (Search for `Tip: Cancel by 09:00`.)
- [ ] Pick a random section, open the real DOCX in Word, and compare by eye.

---

## 7. Connecting it to Steps 2 to 5 (important!)

Your later steps were written for PDFs, and they expect `metadata["page"]`. DOCX records have **`section`** instead, so these lines would fail with **`KeyError: 'page'`**:

| Step | Line today | Problem |
|---|---|---|
| Step 2 | `"chunk_id": f"{meta['source']}_p{meta['page']}_c{i}"` | no `page` in DOCX records |
| Step 2 | `"page": meta["page"],` | no `page` in DOCX records |
| Step 4, 5 | `page {meta['page']}` / `chunk['page']` in prints and citations | no `page` in DOCX records |

### The simple fix

**1. In Step 2, load both files:**

```python
pages = load_pages(Path("../Step_1/output/pages.jsonl"))           # PDFs
pages += load_pages(Path("../Step_1/output/docx_sections.jsonl"))  # DOCX
```

**2. In Step 2's `chunk_page()`, make the ID and metadata work for both:**

```python
meta = page["metadata"]

# PDF records have a page number, DOCX records have a section number
if "page" in meta:
    location = f"p{meta['page']}"
else:
    location = f"s{meta['section_number']}"

chunk_id = f"{meta['source']}_{location}_c{i}"

chunk_metadata = dict(meta)        # copy ALL metadata (page OR section, whichever exists)
```

- **Why `section_number` and not `section` in the ID?** Titles are long and full of spaces and symbols (`7. Role-wise Provisions: Notice Period`), and nothing guarantees two sections never share a title. The **number** is short and always unique inside a file, so IDs never clash. (ChromaDB refuses duplicate IDs.)

**3. In Steps 4 and 5, when you print a citation, use whichever one exists:**

```python
where = f"page {meta['page']}" if "page" in meta else meta["section"]
print(f"[Source: {meta['source']}, {where}]")
```

Then re-run **Step 2 → Step 3 → Step 4** in order, the same as after the PDF tables upgrade.

---

## 8. What this simple version does NOT handle yet (our next steps)

| # | Improvement | Why it matters | Example problem today |
|---|---|---|---|
| 1 | **Part A / Part B tags** | Each DOCX has **Part A (current 2026 rules)** and **Part B (old 2025 rules)**. The lines `Part A - Current Policy` / `Part B - Archived Version 3.0` are **normal paragraphs, not headings**, so they end up glued to the end of the section before them. | The bot might answer *"G3 notice"* from the **old** Part B table. A `version` field in the metadata (`"current"` / `"archived"`) would fix this. |
| 2 | **Very long sections** | Most sections are short (about 150 words), but a few are over 1,000 words. | Chunking (Step 2) already cuts them into smaller pieces, so this is fine for now. |
| 3 | **Bullets** | `List Bullet` paragraphs lose their bullet mark. | Rarely a problem. You could add `"- "` in front of them. |
| 4 | **Merged cells** | python-docx **repeats** the text of a merged cell in every column it covers. | None of our 253 tables have merged cells (I checked), so we skip this. |
| 5 | **XLSX files** | The last 3 files in the dataset. | Their content (salary structure, holidays, settlement) is not in the chatbot yet. |

---

## Quick glossary

| Word | Meaning |
|---|---|
| **DOCX** | The Word file format (Word 2007 and newer). It is really a zip file full of XML. |
| **python-docx (`import docx`)** | The Python library we use to read DOCX files. Install it as `python-docx`, never `docx`. |
| **Paragraph** | One block of text in Word. Empty lines are also (empty) paragraphs. |
| **Style** | A label Word gives each paragraph: `Normal`, `Heading 1`, `Heading 2`, `List Bullet`, ... |
| **Section** (in this guide) | Everything between one `Heading 1` and the next. Our unit of one record. |
| **`iter_inner_content()`** | Goes through the document in reading order, giving paragraphs **and** tables. |
| **Self-describing line** | A table row written as `Column: value; Column: value`, so it makes sense on its own. |
| **Metadata** | Extra information about the text (file, category, section). Used for citations and filters. |
