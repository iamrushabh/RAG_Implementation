# PDF Ingestion: A Step-by-Step Beginner Guide

This guide shows how to build the **ingestion** step of a RAG chatbot, using only the **PDF files** in our dataset.

We start with the **simplest version that works**. Once you understand it fully, we will make it better step by step (see the last section).

---

## 0. What is "ingestion"?

A RAG chatbot works in two phases.

**Phase 1: Prepare the knowledge (done once)**

```
 PDF files  ──►  1. INGESTION  ──►  2. CHUNKING  ──►  3. EMBEDDING  ──►  4. VECTOR DATABASE
              (read the text)    (cut into small   (turn text into    (store everything
                                   pieces)           numbers)           for searching)
```

**Phase 2: Answer questions (every time a user asks)**

```
 Question ──► search the vector DB ──► find the best pieces ──► give them to the LLM ──► Answer
```

**Ingestion = Step 1 only.** Its job is simple:

> Open every PDF, pull out the text, clean it a little, attach a "label" (metadata) saying where the text came from, and save it to a file.

It does **not** cut text into chunks, create embeddings, or talk to any AI model. Those are later steps.

---

## 1. First, LOOK at your data (no code yet)

Always study your data before writing code. Here is what our dataset looks like:

```
TechNova_Employee_Chatbot_Dataset/
├── 1_HR_Policies/
│   ├── Employee_Handbook.pdf          ◄── PDF
│   ├── Leave_Policy.pdf               ◄── PDF
│   └── Work_From_Home_Policy.docx       (ignore for now)
├── 2_Payroll_and_Compensation/
│   ├── Payroll_Guidelines.pdf         ◄── PDF
│   └── ... .docx, .xlsx                 (ignore for now)
├── 3_Attendance_and_Working_Hours/
│   └── Attendance_Policy.pdf          ◄── PDF
├── 4_Employee_Benefits/
│   ├── Health_Insurance_Policy.pdf    ◄── PDF
│   └── PF_and_Gratuity_Guidelines.pdf ◄── PDF
├── 5_IT_and_Technical_Support/
│   ├── Data_Security_Policy.pdf       ◄── PDF
│   └── IT_Handbook.pdf                ◄── PDF
└── 6_Resignation_and_Exit_Management/
    └── Resignation_Policy.pdf         ◄── PDF
```

**9 PDFs, about 258 pages in total.**

### What I noticed after opening the PDFs

| Observation | What it means for our code |
|---|---|
| PDFs are spread across **6 different folders** | We must search **all subfolders**, not just one folder |
| The **folder name** tells us the topic (`1_HR_Policies`) | We can use it as a **category** label for free |
| **Every page** starts with the same 4 lines (shown below) | These lines are useless noise, so we remove them |
| Pages 2 to 6 of each PDF are a **Table of Contents** full of `.  .  .  .` | These pages contain no real answers, so we skip them |
| The text is normal and selectable (not scanned images) | A simple PDF library is enough; we do **not** need OCR |

This is the repeating header found at the top of every page:

```
TechNova Solutions Pvt. Ltd.  |  Leave Policy
TN-HR-POL-002  |  v4.0  |  Effective 1 April 2026
Internal. Uncontrolled when printed.
Page 12
```

And this is the useful text that follows it on page 12 of `Leave_Policy.pdf`:

```
4.3 Earned Leave (EL)
Earned leave accrues at 1.5 days for every completed month of service, giving 18 days in a full year.
...
```

> **Lesson:** 10 minutes spent looking at the data tells you what your code must handle.

---

## 2. Decide what the OUTPUT should look like

Before writing code, decide what you want to produce.

For the simple version, we will save **one record per PDF page**. Each record has two parts:

```json
{
  "text": "4.3 Earned Leave (EL)\nEarned leave accrues at 1.5 days for every completed month ...",
  "metadata": {
    "source": "Leave_Policy.pdf",
    "category": "HR Policies",
    "page": 12
  }
}
```

- **`text`**: the actual content. This is what the chatbot will search through.
- **`metadata`**: the label saying where the text came from. Later, the chatbot can say *"Source: Leave_Policy.pdf, page 12"*, and we can filter, for example "only search HR Policies".

**Why one record per page?** It is the easiest to understand, and the page number makes citations simple. (Later we will split by headings instead, which gives better results.)

We save all records in a **JSONL** file (`pages.jsonl`). JSONL means "one JSON object per line". It is easy to read back, one line at a time.

---

## 3. Install the PDF library

We use **PyMuPDF**. In code we write `import pymupdf`.

Install it **inside the project's virtual environment (`ragenv`)**, because that is the Python your notebook uses:

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install pymupdf
```

> ⚠️ **"No module named ..." in a notebook, but pip said it was installed?**
> Your computer has more than one Python. `pip install` put the package into a different Python than the one your notebook runs on. Check the kernel name in the top-right corner of the notebook (ours is **ragenv**), and install with *that* Python, as shown above. Restart the kernel after installing.

> ⚠️ **Never run `pip install fitz`**, and never put `fitz` in `requirements.txt`. On PyPI, `fitz` is a different, old, unrelated package, and it fails with `ERROR: Failed to build 'fitz'`.
> In older tutorials you will see `import fitz`. That is the **old name** of PyMuPDF. It still works, but the new version shows a warning, so use `import pymupdf` instead.

---

## 4. Build it step by step

Do each step on its own, run it, and look at the output **before** moving to the next one. You can try each small snippet in a test file or in a Python shell.

### Step 4.1: Find all the PDFs in all the folders

```python
from pathlib import Path

DATA_FOLDER = Path("../TechNova_Employee_Chatbot_Dataset/TechNova_Employee_Chatbot_Dataset")

pdf_files = sorted(DATA_FOLDER.rglob("*.pdf"))

for pdf_path in pdf_files:
    print(pdf_path)
```

- `rglob("*.pdf")` means: *search this folder **and every folder inside it** for files ending in `.pdf`.* The "r" stands for **recursive**.
- `sorted(...)` keeps the order the same on every run.

**You should see 9 paths printed.** If you see 0, the `DATA_FOLDER` path is wrong.

> ⚠️ **A relative path (`../`) starts from where your code runs.**
> - Script or notebook in `rag_chatbot/`: use `"../TechNova_Employee_Chatbot_Dataset/..."` (go up 1 folder)
> - Notebook in `rag_chatbot/Step_1/`: use `"../../TechNova_Employee_Chatbot_Dataset/..."` (go up 2 folders)
>
> To see where a path really points, run `print(DATA_FOLDER.resolve())` and `print(DATA_FOLDER.exists())`.
> If you skip this check, an empty list causes `IndexError: list index out of range` later, when you do `pdf_files[0]`.

### Step 4.2: Read the text of ONE PDF

```python
import pymupdf

pdf = pymupdf.open(pdf_files[0])

print("Number of pages:", len(pdf))

first_page = pdf[0]
print(first_page.get_text())
```

- `pymupdf.open(path)` opens the PDF.
- A PDF behaves like a **list of pages**: `pdf[0]` is the first page.
- `page.get_text()` returns all the text of that page as one string.

**You should see the cover page text** ("TECHNOVA SOLUTIONS PVT. LTD. ... Document ID ...").

### Step 4.3: Loop over all pages of the PDF

```python
for page in pdf:
    print("---- Page", page.number + 1, "----")
    print(page.get_text()[:200])   # only the first 200 characters, to keep output short
```

> **Note:** `page.number` starts at **0**, but humans count pages from **1**. That is why we add `+ 1`.

### Step 4.4: Get the category from the folder name

Every PDF lives in a folder like `1_HR_Policies`. We want `"HR Policies"`.

```python
def get_category(folder_name):
    parts = folder_name.split("_", 1)      # "1_HR_Policies" -> ["1", "HR_Policies"]
    return parts[1].replace("_", " ")      # "HR_Policies"   -> "HR Policies"

print(get_category("1_HR_Policies"))                # HR Policies
print(get_category("4_Employee_Benefits"))          # Employee Benefits
```

- `split("_", 1)` splits only at the **first** underscore, which separates the number from the name.
- `pdf_path.parent.name` gives the name of the folder that contains a file. We will use it in the final code.

### Step 4.5: Remove the repeating header lines

We check each line. If it looks like one of the 4 header lines, we throw it away.

```python
def is_junk_line(line):
    if line.startswith("TechNova Solutions Pvt. Ltd."):   # header line 1
        return True
    if line.startswith("TN-") and "|" in line:          # header line 2: "TN-HR-POL-002 | v4.0 | ..."
        return True
    if line.startswith("Internal. Uncontrolled"):        # header line 3
        return True
    if line.startswith("Page ") and line[5:].isdigit():  # header line 4: "Page 12"
        return True
    return False


def clean_page_text(text):
    good_lines = []
    for line in text.split("\n"):     # go through the page line by line
        line = line.strip()           # remove spaces at the start and end
        if line == "":
            continue                  # skip empty lines
        if is_junk_line(line):
            continue                  # skip header lines
        good_lines.append(line)
    return "\n".join(good_lines)      # glue the good lines back together
```

> **Why not delete it with one "smart" rule?** Simple, readable rules are easier to debug. If something goes wrong, you can see exactly which rule caused it.

### Step 4.6: Skip the Table of Contents pages

Contents pages are full of dot lines like `.  .  .  .  .  . 35`. A normal page never has this pattern many times.

```python
def is_contents_page(text):
    return text.count(" .  .  .") >= 5
```

If the dot pattern appears 5 or more times, we treat it as a contents page and skip it.

> I checked this rule against our PDFs. It skips **only** the Contents pages (pages 2 to 6 of each file) and no real content pages.

### Step 4.7: Put it together for ONE PDF

Now combine steps 4.2 to 4.6 into one function. It reads one PDF and returns a list of records, one per page.

```python
def read_pdf(pdf_path):
    records = []
    pdf = pymupdf.open(pdf_path)

    for page in pdf:
        raw_text = page.get_text()

        if is_contents_page(raw_text):
            continue                          # skip Table of Contents

        text = clean_page_text(raw_text)
        if text == "":
            continue                          # skip blank pages

        record = {
            "text": text,
            "metadata": {
                "source": pdf_path.name,                        # "Leave_Policy.pdf"
                "category": get_category(pdf_path.parent.name), # "HR Policies"
                "page": page.number + 1,
            },
        }
        records.append(record)

    pdf.close()
    return records
```

### Step 4.8: Run it for ALL PDFs and save the result

```python
import json

all_records = []
for pdf_path in pdf_files:
    records = read_pdf(pdf_path)
    all_records.extend(records)       # add this PDF's pages to the big list

# open() can create a FILE, but not a FOLDER, so create the folder first
OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)          # exist_ok=True: no error if it already exists
OUTPUT_FILE = OUTPUT_FOLDER / "pages.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record in all_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Total pages saved:", len(all_records))
print("Saved to:", OUTPUT_FILE.resolve())
```

- `mkdir(exist_ok=True)` creates the `output` folder. Without it you get `FileNotFoundError: No such file or directory: 'output/pages.jsonl'`.
- `extend` adds **all items** of one list into another (`append` would add the whole list as a single item).
- `encoding="utf-8"` and `ensure_ascii=False` keep special characters such as `₹` readable.

---

## 5. The complete simple file

Here are all the steps together in one file. Save it as `rag_chatbot/simple_ingestion.py`.

> This is a **new** file. It does not replace your existing `ingestion.py`, so nothing that already works will break.

```python
"""
SIMPLE PDF INGESTION
--------------------
1. Find every PDF in every folder of the dataset
2. Read each page's text
3. Remove repeating header lines and skip Table-of-Contents pages
4. Attach metadata (file name, category, page number)
5. Save everything to output/pages.jsonl (one JSON record per line)
"""
import json
from pathlib import Path

import pymupdf  # the library that reads PDF files


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent      # the rag_chatbot folder
DATA_FOLDER = THIS_FOLDER.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
OUTPUT_FILE = THIS_FOLDER / "output" / "pages.jsonl"


# ---------------------------------------------------------------
# Step A: find every PDF in every folder
# ---------------------------------------------------------------
def find_pdfs(folder):
    return sorted(folder.rglob("*.pdf"))


# ---------------------------------------------------------------
# Step B: folder name -> category   ("1_HR_Policies" -> "HR Policies")
# ---------------------------------------------------------------
def get_category(folder_name):
    parts = folder_name.split("_", 1)
    return parts[1].replace("_", " ")


# ---------------------------------------------------------------
# Step C: remove the header lines that repeat on every page
# ---------------------------------------------------------------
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
        if line == "":
            continue
        if is_junk_line(line):
            continue
        good_lines.append(line)
    return "\n".join(good_lines)


# ---------------------------------------------------------------
# Step D: detect Table-of-Contents pages (full of " .  .  . 35")
# ---------------------------------------------------------------
def is_contents_page(text):
    return text.count(" .  .  .") >= 5


# ---------------------------------------------------------------
# Step E: read ONE pdf -> list of page records
# ---------------------------------------------------------------
def read_pdf(pdf_path):
    records = []
    pdf = pymupdf.open(pdf_path)

    for page in pdf:
        raw_text = page.get_text()

        if is_contents_page(raw_text):
            continue

        text = clean_page_text(raw_text)
        if text == "":
            continue

        record = {
            "text": text,
            "metadata": {
                "source": pdf_path.name,
                "category": get_category(pdf_path.parent.name),
                "page": page.number + 1,
            },
        }
        records.append(record)

    pdf.close()
    return records


# ---------------------------------------------------------------
# Step F: run everything and save the result
# ---------------------------------------------------------------
def main():
    pdf_files = find_pdfs(DATA_FOLDER)
    print(f"Found {len(pdf_files)} PDF files\n")

    all_records = []
    for pdf_path in pdf_files:
        records = read_pdf(pdf_path)
        print(f"{pdf_path.name:<35} -> {len(records)} pages kept")
        all_records.extend(records)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)   # create the output folder if it is missing
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nTotal pages saved: {len(all_records)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### How to run it

```bash
cd rag_chatbot
python simple_ingestion.py
```

### What you should see

I ran this code on our dataset, and this is the real output:

```
Found 9 PDF files

Employee_Handbook.pdf               -> 43 pages kept
Leave_Policy.pdf                    -> 44 pages kept
Payroll_Guidelines.pdf              -> 31 pages kept
Attendance_Policy.pdf               -> 25 pages kept
Health_Insurance_Policy.pdf         -> 24 pages kept
PF_and_Gratuity_Guidelines.pdf      -> 17 pages kept
Data_Security_Policy.pdf            -> 15 pages kept
IT_Handbook.pdf                     -> 16 pages kept
Resignation_Policy.pdf              -> 15 pages kept

Total pages saved: 230
Saved to: ...\rag_chatbot\output\pages.jsonl
```

258 pages went in and 230 came out. The 28 missing pages are the Table-of-Contents pages we skipped on purpose.

---

## 6. Always CHECK the output

Never assume ingestion worked. Open `output/pages.jsonl` and look at a few lines, or run this:

```python
import json

with open("output/pages.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

print("Total records:", len(records))
print(records[10]["metadata"])
print(records[10]["text"][:500])
```

**Checklist:**

- [ ] Are there 9 different `source` file names?
- [ ] Do the `category` values look right (no `1_` numbers, no underscores)?
- [ ] Is the header text (`TechNova Solutions Pvt. Ltd. | ...`, `Page 12`) **gone**?
- [ ] Is the real policy text (e.g. "4.3 Earned Leave (EL) ...") **still there**?
- [ ] Pick a random page, open the real PDF at that page, and compare the text by eye.

---

## 7. What this simple version does NOT handle yet (our next steps)

This is on purpose. Learn one thing at a time. Here is the order I suggest:

| # | Improvement | Why it matters | Example problem today |
|---|---|---|---|
| 1 | **Chunking** (the next pipeline step, not ingestion) | One page can be too long for good search. We cut pages into smaller overlapping pieces. | A page about 3 leave types gives a mixed search result. |
| 2 | **Split by headings instead of pages** | A topic like "4.5 Maternity Leave" can start on one page and end on the next. | Half of a rule is on page 12 and half is on page 13. |
| 3 | **Version / Part A–B tags** | Each PDF has **Part A (current 2026 rules)** and **Part B (old 2025 rules)** with *different numbers*. | The bot might answer with the **old** rule. |
| 4 | **Tables** | `get_text()` reads tables cell by cell, so rows get mixed up. | "Grade 3 → 20 days" turns into separate lines with no link between them. |
| 5 | **Joining broken lines** | PDF lines end where the page width ends, not where the sentence ends. | "...if the employee\nwas on the rolls..." |
| 6 | **DOCX and XLSX files** | The other 9 files in the dataset. | Their content is not in the chatbot at all yet. |

Your existing `ingestion.py` already does numbers 2 to 6. That is why it looked complicated: it does six things at once. Once this simple version is clear, we will add these improvements **one at a time**, and each one will make sense.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: search your documents first, then let the LLM answer using what was found. |
| **Ingestion** | Reading raw files and turning them into clean text + metadata. |
| **Metadata** | Extra information about the text (file name, page, category). It is not searched as content, but it is used for citations and filters. |
| **Chunk** | A small piece of text (a few paragraphs) that gets searched. |
| **Embedding** | A list of numbers that represents the meaning of a text, so similar meanings can be found. |
| **JSONL** | A file with one JSON object per line. |
| **PyMuPDF (`import pymupdf`)** | The Python library we use to open PDFs and read their text. |
| **OCR** | Reading text from images. Only needed for scanned PDFs (not ours). |
