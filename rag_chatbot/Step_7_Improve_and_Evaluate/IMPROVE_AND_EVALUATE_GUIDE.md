# Step 7: Make the RAG Accurate, and Prove It with Evaluation

You've built a working chatbot (Steps 1 to 6). This guide makes it **accurate** and **measures** how accurate it is.

Everything here was **built and tested on your real 15 documents**. The numbers in this guide are real measurements, not guesses.

**What you'll get at the end:**

| | Now (Steps 1–6) | After this guide |
|---|---|---|
| Documents used | 9 PDFs | **9 PDFs + 6 Word (DOCX) files** |
| Tables | Flattened (column names lost) | **Every row keeps its column names** (PDF **and** DOCX) |
| Old 2025 rules shown for normal questions | **23 of 81** chunks | **0** |
| Test questions where the right fact is found (top 4) | **17 / 24** | **23 / 24** |
| Ranking quality (MRR, 1.0 = always first) | **0.60** | **0.80** |
| Evaluation | A few manual checks | **A 28-question test set + 2 evaluation scripts** |

---

## 0. The golden rule

> **Measure → change ONE thing → measure again.**

If you change five things at once and the score goes up, you don't know which change helped. If it goes down, you don't know which change hurt. That's why this guide does **evaluation first** (Phase A), and only then the improvements.

---

## 1. What I analysed, and what I found

I went through Steps 1 to 6 and **all 15 documents** (9 PDF + 6 DOCX).

### What the documents look like

| Finding | Details | What it means for us |
|---|---|---|
| **Every document has 3 Parts** | **Part A** = current rules (v4.0, from 1 April 2026), **Part B** = old rules (v3.0, 2025), **Part C** = reference (comparison, glossary, contacts) | Old and new rules sit side by side, **with different numbers** |
| **Old and new numbers differ** | Casual leave: 7 days (2025) vs **8** (2026). Paternity: 5 vs **10**. Earned leave: 15 vs **18** | Mixing them gives **wrong answers** |
| **PDF headings are very regular** | 24pt = "Part …", 16pt bold = chapter ("4. Leave Types…"), 12pt bold = section ("4.5 Maternity Leave") | We can **split by section** using font sizes |
| **DOCX headings use Word styles** | `Heading 1` = chapter, `Heading 2` = section, Part titles are normal paragraphs | Even easier to split by section |
| **Tables are everywhere** | PDFs: **439 tables on 184 of 258 pages**. DOCX: **30–50% of all words are in tables** | Tables **must** be handled |
| **6 DOCX files hold unique answers** | Notice period by grade, laptop return, WFH days, medical limits, shift allowances, bonus | Right now the bot **cannot** answer these |
| **The DOCX page header is not in the body** | Unlike the PDFs | No header cleaning needed for DOCX |

### What limits accuracy today (measured)

| # | Problem | Evidence |
|---|---|---|
| 1 | **Old and new rules are mixed** | For 18 of 20 typical questions, at least one **old 2025** chunk is in the top 4. For 5 of 20, the **top** result is old. Most old chunks don't say they're old, so the LLM can't tell |
| 2 | **6 DOCX files are missing** | 0 of 6 DOCX questions can be answered |
| 3 | **Tables are flattened** | "Is sick leave encashable?" can't be answered: the "No" is separated from the "Encashable" column |
| 4 | **Chunks ignore sections** | One chunk mixes "4.5 Maternity" and "4.6 Adoption", and sections are cut at page breaks |
| 5 | **Chunks don't say what they are** | A chunk doesn't know its document, section or version |

### Is evaluation possible now? Yes, and it's the first thing we do

**Decision:** evaluation is possible now, at **two levels**:

| Level | What it checks | Needs | Cost | When to run |
|---|---|---|---|---|
| **Retrieval evaluation** | Did the search find the right fact, in the right file? | Nothing extra | **Free**, about 30 seconds | After **every** change |
| **Answer evaluation** | Is the final answer correct, cited, and honest? | Your Gemini key | About 50 Gemini calls, **about 5 minutes** | After **big** changes |

**What we can't evaluate yet (and that's OK):** real employees' questions (we don't have any yet) and follow-up conversations (the bot has no memory yet).

---

## 2. The plan

```
 Phase A  EVALUATION FIRST     test set + scripts → measure the BASELINE (today's bot)
    │
 Phase B  BETTER INGESTION      PDF + DOCX, sections, tables, version labels
 Phase C  BETTER CHUNKING       chunk per section, keep rows whole, add a context header
 Phase D  REBUILD               re-run embeddings (Step 3) + database (Step 4)
    │
 Phase E  SMARTER RETRIEVER     hide old rules unless asked → measure again
 Phase F  ANSWER EVALUATION     check the final answers with Gemini
    │
 Phase G  WHAT'S NEXT           the remaining problems, in order
```

**New and changed files** (the old ones keep working, so you can always compare):

```
rag_chatbot/
├── Step_1/ingestion_v2.py                 ◄ NEW (Phase B)  → output/sections.jsonl
├── Step_2_Chunking/chunking_v2.py         ◄ NEW (Phase C)  → output/chunks_v2.jsonl
├── Step_3_Embeddings/                     ◄ re-run with 2 small changes (Phase D) → output/embeddings_v2.jsonl
├── Step_4_Vector_Database/                ◄ re-run with 2 small changes (Phase D) → collection "technova_v2"
├── Step_5_Retriever/retriever_v2.py       ◄ NEW (Phase A, switched on in Phase E)
├── Step_6_Generation/generator_v2.py      ◄ NEW (Phase F)
└── Step_7_Improve_and_Evaluate/
    ├── test_set.json                      ◄ NEW (Phase A)
    ├── eval_retrieval.py                  ◄ NEW (Phase A)
    └── eval_answers.py                    ◄ NEW (Phase F)
```

> All `v2` files are **`.py` scripts**, not notebooks. Run them from a terminal in their own folder, e.g.
> `cd rag_chatbot\Step_1` then `..\..\ragenv\Scripts\python.exe ingestion_v2.py`.
> You can still copy the functions into notebooks to explore them step by step.

---

## Phase A: Evaluation first

### A1. The test set: questions with known answers

A **test set** is like an exam with an answer key. For each question, we write down **which file** has the answer and **a short piece of text the answer must contain**. I looked up every answer in your documents.

There are **5 types** of question, because each type tests a different weakness:

| Type | Count | Tests… | Example |
|---|---|---|---|
| `fact` | 9 | Normal text in PDFs | "How many weeks of maternity leave do I get?" → `26 weeks` |
| `table` | 6 | Answers **inside tables** | "Can I carry forward my casual leave?" → `lapses on 31 March` |
| `docx` | 6 | Answers in **Word files** | "Notice period for a G1 employee?" → `45` |
| `old_version` | 3 | Questions **about the 2025 rules** | "Casual leave under the 2025 policy?" → `7 days` |
| `unanswerable` | 4 | Things **not** in any document | "Can I bring my pet dog to the office?" |

> I checked that "pet" and "share price" appear **nowhere** in the 15 files. So for those questions, the only correct answer is "I don't know".

Save this as `rag_chatbot/Step_7_Improve_and_Evaluate/test_set.json`:

```json
[
 {"id": "q01", "type": "fact",  "question": "How many days of earned leave do I get in a year?", "sources": ["Leave_Policy.pdf"], "answer_contains": "18 days"},
 {"id": "q02", "type": "fact",  "question": "How many weeks of maternity leave do I get?", "sources": ["Leave_Policy.pdf"], "answer_contains": "26 weeks"},
 {"id": "q03", "type": "fact",  "question": "What percentage of my basic salary goes to PF?", "sources": ["Payroll_Guidelines.pdf", "PF_and_Gratuity_Guidelines.pdf"], "answer_contains": "12%"},
 {"id": "q04", "type": "fact",  "question": "Can I use ChatGPT for company work?", "sources": ["Employee_Handbook.pdf", "Data_Security_Policy.pdf"], "answer_contains": "approved"},
 {"id": "q05", "type": "fact",  "question": "When is salary credited every month?", "sources": ["Payroll_Guidelines.pdf"], "answer_contains": "last working day"},
 {"id": "q06", "type": "fact",  "question": "Can I withdraw my resignation after submitting it?", "sources": ["Resignation_Policy.pdf"], "answer_contains": "7 calendar days"},
 {"id": "q07", "type": "fact",  "question": "Within how many days must the grievance committee resolve a grievance?", "sources": ["Employee_Handbook.pdf"], "answer_contains": "30 days"},
 {"id": "q08", "type": "fact",  "question": "How many days of paternity leave do I get?", "sources": ["Leave_Policy.pdf"], "answer_contains": "10 working days"},
 {"id": "q09", "type": "fact",  "question": "How soon must I report a phishing click?", "sources": ["Data_Security_Policy.pdf"], "answer_contains": "1 hour"},
 {"id": "q10", "type": "table", "question": "Can I carry forward my casual leave to next year?", "sources": ["Leave_Policy.pdf"], "answer_contains": "lapses on 31 March"},
 {"id": "q11", "type": "table", "question": "How many sick leave days can I accumulate?", "sources": ["Leave_Policy.pdf"], "answer_contains": "30 days"},
 {"id": "q12", "type": "table", "question": "How many days of earned leave can I encash every year?", "sources": ["Leave_Policy.pdf"], "answer_contains": "15 days"},
 {"id": "q13", "type": "table", "question": "How many days of bereavement leave do I get?", "sources": ["Leave_Policy.pdf"], "answer_contains": "5 working days"},
 {"id": "q14", "type": "table", "question": "What is the approval time for a PF transfer claim?", "sources": ["PF_and_Gratuity_Guidelines.pdf"], "answer_contains": "7 working days"},
 {"id": "q15", "type": "table", "question": "Which grade is a Vice President?", "sources": ["Employee_Handbook.pdf"], "answer_contains": "G9"},
 {"id": "q16", "type": "docx",  "question": "What is the notice period for a G1 employee?", "sources": ["Notice_Period_Policy.docx"], "answer_contains": "45"},
 {"id": "q17", "type": "docx",  "question": "When must I return my laptop when I leave the company?", "sources": ["Laptop_and_Asset_Policy.docx"], "answer_contains": "2 working days"},
 {"id": "q18", "type": "docx",  "question": "How many days a week can I work from home?", "sources": ["Work_From_Home_Policy.docx"], "answer_contains": "2 days a week"},
 {"id": "q19", "type": "docx",  "question": "What is the yearly medical reimbursement limit for grades G4 to G6?", "sources": ["Medical_Reimbursement_Policy.docx"], "answer_contains": "24,000"},
 {"id": "q20", "type": "docx",  "question": "How much is the night shift allowance?", "sources": ["Shift_Management_Policy.docx"], "answer_contains": "500"},
 {"id": "q21", "type": "docx",  "question": "What is the minimum statutory bonus percentage?", "sources": ["Bonus_Increment_Policy.docx"], "answer_contains": "8.33%"},
 {"id": "q22", "type": "old_version", "question": "How many casual leave days did employees get under the 2025 policy?", "sources": ["Leave_Policy.pdf"], "answer_contains": "7 days"},
 {"id": "q23", "type": "old_version", "question": "What was the paternity leave in the old 2025 policy?", "sources": ["Leave_Policy.pdf"], "answer_contains": "5 days"},
 {"id": "q24", "type": "old_version", "question": "How many days of earned leave per year were given in version 3.0?", "sources": ["Leave_Policy.pdf"], "answer_contains": "15 days"},
 {"id": "q25", "type": "unanswerable", "question": "What is the capital of France?", "sources": [], "answer_contains": ""},
 {"id": "q26", "type": "unanswerable", "question": "Give me a recipe for chocolate cake", "sources": [], "answer_contains": ""},
 {"id": "q27", "type": "unanswerable", "question": "Can I bring my pet dog to the office?", "sources": [], "answer_contains": ""},
 {"id": "q28", "type": "unanswerable", "question": "What is the TechNova share price today?", "sources": [], "answer_contains": ""}
]
```

**Why `sources` is a list:** some facts are in more than one file (`8.33%` appears in 3 files: bonus, payroll and PF). We only count a hit if the fact comes from a file where it **answers this question**.

> **A lesson I learned while building this:** my first key for q18 was `"2 WFH days"`, and the test said "miss". But the retrieved chunk said *"Up to 2 days a week (Monday and Friday)"*, which is **correct**, just in different words. **When a test fails, read the chunk before blaming the chatbot.** The key was too strict, so I fixed it.

### A2. The measurements, in plain words

| Measurement | Plain meaning | Good value |
|---|---|---|
| **Found in top 4** (hit rate) | Out of 24 answerable questions, how often is the right fact in the 4 chunks the LLM reads? | As high as possible |
| **MRR** (Mean Reciprocal Rank) | **How high** the right chunk is ranked. Rank 1 = 1.0, rank 2 = 0.5, rank 3 = 0.33, rank 4 = 0.25, not found = 0. Then the average | Close to 1.0 |
| **Old chunks for current questions** | How many 2025 chunks are shown for normal questions | **0** |
| **Unanswerable → nothing retrieved** | For off-topic questions, did the retriever find nothing (so the LLM isn't even asked)? | Higher is better (but the LLM is the second safety net) |

### A3. The retriever v2 (used for measuring now, upgraded in Phase E)

The evaluation script needs a retriever to test. We write `retriever_v2.py` now, with **two switches** at the top, so the **same** script can measure the **old** and the **new** database.

Save as `rag_chatbot/Step_5_Retriever/retriever_v2.py`:

```python
"""
RETRIEVER V2: same as Step 5, plus
- skips ARCHIVED (old 2025) chunks, unless the question asks about old rules
- shows the section name in the sources
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

THIS_FOLDER = Path(__file__).parent
DB_FOLDER = THIS_FOLDER.parent / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_policies"   # Phase A: the OLD collection.  Phase E: "technova_v2"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

TOP_K = 4
MIN_SCORE = 0.60
VERSION_FILTER = False       # Phase A: False.  Phase E: True (hide old 2025 rules)
OLD_WORDS = ["2025", "old", "previous", "earlier", "archived", "version 3", "last year"]

model = SentenceTransformer(MODEL_NAME)
collection = chromadb.PersistentClient(path=str(DB_FOLDER)).get_collection(COLLECTION_NAME)


def asks_about_old_rules(question):
    q = question.lower()
    return any(word in q for word in OLD_WORDS)


def retrieve(question, top_k=TOP_K, min_score=MIN_SCORE):
    vector = model.encode(question, normalize_embeddings=True).tolist()

    where = None
    if VERSION_FILTER and not asks_about_old_rules(question):
        where = {"version": {"$ne": "archived"}}      # hide old rules

    results = collection.query(query_embeddings=[vector], n_results=top_k, where=where)

    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        score = 1 - distance
        if score < min_score:
            continue
        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta["source"],
            "section": meta.get("section", ""),       # .get(): old chunks have no section
            "page": meta.get("page", 0),
            "version": meta.get("version", "unknown"),
            "text": text,
        })
    return found


def source_label(chunk):
    label = chunk["source"]
    if chunk["section"]:
        label += f", {chunk['section']}"
    if chunk["page"]:                      # DOCX files have no page numbers (page = 0)
        label += f", page {chunk['page']}"
    return label


def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)
```

What's new compared to Step 5:

- **`where = {"version": {"$ne": "archived"}}`**: a ChromaDB filter. `$ne` means **"not equal"**, so this means "only chunks whose version is **not** archived". (It only works on the v2 database, which has version labels. That's why the switch is `False` for now.)
- **`asks_about_old_rules`**: if the question contains words like "2025" or "old", we **don't** filter, because the user **wants** the old rules.
- **`meta.get("section", "")`**: `.get` returns a default value instead of crashing when a key is missing. Old chunks have no `section`, new ones do.

### A4. The retrieval evaluation script

Save as `rag_chatbot/Step_7_Improve_and_Evaluate/eval_retrieval.py`:

```python
"""
RETRIEVAL EVALUATION (free: no LLM, no API key)
For each test question: did the retriever find the right fact, in the right file, in the top K?
"""
import json
import sys
from pathlib import Path

THIS_FOLDER = Path(__file__).parent
sys.path.append(str(THIS_FOLDER.parent / "Step_5_Retriever"))
from retriever_v2 import retrieve, TOP_K   # noqa: E402

TEST_FILE = THIS_FOLDER / "test_set.json"


def normalise(text):
    return " ".join(text.lower().split())


def check_question(test):
    found = retrieve(test["question"])
    rank = 0                                   # 0 = not found
    for i, chunk in enumerate(found, start=1):
        right_file = chunk["source"] in test["sources"]
        right_fact = normalise(test["answer_contains"]) in normalise(chunk["text"])
        if right_file and right_fact:
            rank = i
            break
    return {
        "id": test["id"],
        "type": test["type"],
        "question": test["question"],
        "rank": rank,
        "found_nothing": len(found) == 0,
        "old_chunks": sum(1 for c in found if c["version"] == "archived"),
        "chunks": len(found),
    }


def main():
    tests = json.load(open(TEST_FILE, encoding="utf-8"))
    results = [check_question(t) for t in tests]

    answerable = [r for r in results if r["type"] != "unanswerable"]
    print(f"\n{'type':<13} {'found in top ' + str(TOP_K):<16} MRR")
    for typ in ["fact", "table", "docx", "old_version"]:
        rows = [r for r in answerable if r["type"] == typ]
        hits = sum(1 for r in rows if r["rank"] > 0)
        mrr = sum(1 / r["rank"] for r in rows if r["rank"] > 0) / len(rows)
        print(f"{typ:<13} {hits}/{len(rows):<14} {mrr:.2f}")
    hits = sum(1 for r in answerable if r["rank"] > 0)
    mrr = sum(1 / r["rank"] for r in answerable if r["rank"] > 0) / len(answerable)
    print(f"{'ALL':<13} {hits}/{len(answerable):<14} {mrr:.2f}")

    current = [r for r in results if r["type"] in ("fact", "table", "docx")]
    print(f"\nOld (archived) chunks shown for current-rule questions: "
          f"{sum(r['old_chunks'] for r in current)}/{sum(r['chunks'] for r in current)}")
    unanswerable = [r for r in results if r["type"] == "unanswerable"]
    print(f"Unanswerable questions where nothing was retrieved: "
          f"{sum(r['found_nothing'] for r in unanswerable)}/{len(unanswerable)}")

    print("\nMisses (read these chunks yourself!):")
    for r in answerable:
        if r["rank"] == 0:
            print(f"  {r['id']}: {r['question']}")

    json.dump(results, open(THIS_FOLDER / "retrieval_results.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
```

- **`normalise`** makes the comparison ignore capital letters and extra spaces, so `"26 Weeks"` matches `"26 weeks"`.
- **A hit needs BOTH the right file AND the right fact** in the same chunk.
- Results are also saved to `retrieval_results.json`, so you can compare runs later.

### A5. Measure the baseline

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe eval_retrieval.py
```

**Real result (your current chatbot):**

```
type          found in top 4   MRR
fact          9/9              0.86
table         5/6              0.72
docx          0/6              0.00
old_version   3/3              0.75
ALL           17/24             0.60

Unanswerable questions where nothing was retrieved: 2/4

Misses (read these chunks yourself!):
  q10: Can I carry forward my casual leave to next year?
  q16 ... q21: (all six DOCX questions)
```

**Write this down. It's your baseline.** (The script shows `Old chunks: 0/81` here only because the old database has **no version labels**, so it can't count them. Counted by page numbers, it's really **23 of 81**.)

---

## Phase B: Better ingestion (PDF + DOCX, sections, tables, versions)

This is the biggest change. One new file reads **both** PDFs and DOCX files, and for each document it does four new things:

| # | New idea | Why |
|---|---|---|
| 1 | **One record per SECTION** (not per page) | A topic like "4.5 Maternity Leave" stays together, even across a page break |
| 2 | **Version label** on every section (`current` / `archived` / `reference`) | Fixes the old-vs-new problem |
| 3 | **Tables → self-describing rows** (PDF **and** DOCX) | `Leave type: Sick Leave; Encashable: No` |
| 4 | **DOCX files** are read too | The 6 missing documents |

### B1. Idea 1: sections from headings

**PDF:** we use the **font size** of each line (you saw this in the analysis):

```python
def line_kind(span, text):
    bold = "Bold" in span["font"] or bool(span["flags"] & 16)
    size = span["size"]
    if size >= 20 and text.startswith("Part "):
        return "part"            # "Part B - Archived Version 3.0 (2025)"   (24pt)
    if bold and size >= 15:
        return "chapter"         # "4. Leave Types and Entitlements"        (16pt bold)
    if bold and size >= 11.5:
        return "section"         # "4.5 Maternity Leave"                    (12pt bold)
    return "text"
```

- `span` is a piece of a line with **one** font. PyMuPDF gives it via `page.get_text("dict")`.
- `span["flags"] & 16` is how PyMuPDF marks **bold** text. (`&` checks one "bit" of a number. Just copy it.)

**DOCX:** Word already knows its headings: `paragraph.style.name` is `"Heading 1"` (chapter) or `"Heading 2"` (section).

### B2. Idea 2: the version label

When we see a **Part** title, we remember which Part we're in, and every section after it gets that label:

```python
VERSION_OF_PART = {"0": "reference", "A": "current", "B": "archived", "C": "reference"}
```

- **"0"** = everything **before** Part A (cover page, document control)
- **A** = current rules, **B** = old 2025 rules, **C** = reference

### B3. A helper that collects sections

Both readers (PDF and DOCX) feed lines into the **same** helper. It starts a new section at every heading:

```python
class SectionCollector:
    """Collects lines and starts a new section at every heading."""

    def __init__(self, source, category, doc_type):
        self.base = {"source": source, "category": category, "doc_type": doc_type}
        self.sections = []
        self.part = "0"
        self.chapter = "Document information"
        self.section = "Document information"
        self.page = 0
        self.lines = []

    def flush(self):                      # save the lines collected so far as one section
        if self.lines:
            meta = dict(self.base)
            meta.update(part=self.part, version=VERSION_OF_PART[self.part],
                        chapter=self.chapter, section=self.section, page=self.page)
            self.sections.append({"text": "\n".join(self.lines), "metadata": meta})
        self.lines = []

    def new_part(self, title, page=0):
        self.flush()
        self.part = title[5]              # "Part B - Archived ..." -> "B"
        self.chapter = title
        self.section = title
        self.page = page

    def new_chapter(self, title, page=0):
        self.flush()
        self.chapter = title
        self.section = title
        self.page = page

    def new_section(self, title, page=0):
        self.flush()
        self.section = title
        self.page = page

    def add(self, text, page=0):
        if not self.lines:
            self.page = page or self.page     # remember the page where the section starts
        self.lines.append(text)
```

> **What's a `class`?** A way to keep **data** (`self.part`, `self.lines`, …) and **functions that use it** (`flush`, `add`, …) together. `self` means "this collector". Think of it as a **notebook** that remembers which Part, chapter and section we're in while we read the document from top to bottom.

> **A bug I found while testing (and fixed above):** at first, `new_part` didn't change the section name. So the intro text of Part B got the name of the **previous** chapter ("16. HR Circulars"). Now a new Part also sets the section name to the Part title.

### B4. DOCX tables (and merged cells)

Word tables can have **merged cells**. python-docx returns a merged cell **once per column it covers**, so the same text appears twice in a row. We keep it only once:

```python
def docx_table_rows(table):
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            if not cells or cell.text != cells[-1]:   # merged cells repeat: keep one
                cells.append(cell.text)
        rows.append(cells)
    return rows
```

Then **the same `table_to_text`** as the PDF tables guide turns the rows into self-describing lines. **One function for both file types.** Real result (Notice_Period_Policy.docx):

```
Grade / category: Notice (calendar days)
Intern: 7
Probation: 30
G1: 45
...
```

### B5. The complete file

Save as `rag_chatbot/Step_1/ingestion_v2.py`:

```python
"""
INGESTION V2: PDF + DOCX, section-aware, table-aware, version-labelled
Output: output/sections.jsonl  (one record per SECTION, not per page)
"""
import json
import re
import time
from pathlib import Path

import docx
import pymupdf

THIS_FOLDER = Path(__file__).parent                       # rag_chatbot/Step_1
DATA_FOLDER = THIS_FOLDER.parent.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
OUTPUT_FOLDER = THIS_FOLDER / "output"
OUTPUT_FILE = OUTPUT_FOLDER / "sections.jsonl"

VERSION_OF_PART = {"0": "reference", "A": "current", "B": "archived", "C": "reference"}


# ---------- shared helpers ----------
def get_category(folder_name):
    return folder_name.split("_", 1)[1].replace("_", " ")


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
            parts = [f"{name}: {value}" for name, value in zip(header, row) if value != ""]
            lines.append("; ".join(parts))
    return "\n".join(lines)


class SectionCollector:
    """Collects lines and starts a new section at every heading."""

    def __init__(self, source, category, doc_type):
        self.base = {"source": source, "category": category, "doc_type": doc_type}
        self.sections = []
        self.part = "0"
        self.chapter = "Document information"
        self.section = "Document information"
        self.page = 0
        self.lines = []

    def flush(self):
        if self.lines:
            meta = dict(self.base)
            meta.update(part=self.part, version=VERSION_OF_PART[self.part],
                        chapter=self.chapter, section=self.section, page=self.page)
            self.sections.append({"text": "\n".join(self.lines), "metadata": meta})
        self.lines = []

    def new_part(self, title, page=0):
        self.flush()
        self.part = title[5]          # "Part B - Archived ..." -> "B"
        self.chapter = title
        self.section = title
        self.page = page

    def new_chapter(self, title, page=0):
        self.flush()
        self.chapter = title
        self.section = title
        self.page = page

    def new_section(self, title, page=0):
        self.flush()
        self.section = title
        self.page = page

    def add(self, text, page=0):
        if not self.lines:
            self.page = page or self.page
        self.lines.append(text)


# ---------- PDF ----------
def is_contents_page(text):
    return text.count(" .  .  .") >= 5


def is_inside(box, table_box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return table_box[0] <= cx <= table_box[2] and table_box[1] <= cy <= table_box[3]


def line_kind(span, text):
    bold = "Bold" in span["font"] or bool(span["flags"] & 16)
    size = span["size"]
    if size >= 20 and text.startswith("Part "):
        return "part"
    if bold and size >= 15:
        return "chapter"
    if bold and size >= 11.5:
        return "section"
    return "text"


def page_items(page):
    """All lines and tables of one page, top to bottom, as (y, kind, text)."""
    tables = page.find_tables().tables
    boxes = [t.bbox for t in tables]
    items = [(t.bbox[1], "table", table_to_text(t.extract())) for t in tables]
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if text == "" or is_junk_line(text):
                continue
            if any(is_inside(line["bbox"], b) for b in boxes):
                continue                                   # inside a table: already added
            items.append((line["bbox"][1], line_kind(line["spans"][0], text), text))
    items.sort(key=lambda item: item[0])
    return items


def read_pdf(path):
    sc = SectionCollector(path.name, get_category(path.parent.name), "pdf")
    pdf = pymupdf.open(path)
    for page in pdf:
        if is_contents_page(page.get_text()):
            continue
        page_no = page.number + 1
        for y, kind, text in page_items(page):
            if kind == "part":
                sc.new_part(text, page_no)
            elif kind == "chapter":
                sc.new_chapter(text, page_no)
            elif kind == "section":
                sc.new_section(text, page_no)
            elif text:
                sc.add(text, page_no)
    sc.flush()
    pdf.close()
    return sc.sections


# ---------- DOCX ----------
def docx_table_rows(table):
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            if not cells or cell.text != cells[-1]:   # merged cells repeat: keep one
                cells.append(cell.text)
        rows.append(cells)
    return rows


def read_docx(path):
    sc = SectionCollector(path.name, get_category(path.parent.name), "docx")
    document = docx.Document(path)
    in_contents = False
    for item in document.iter_inner_content():        # paragraphs AND tables, in order
        if isinstance(item, docx.table.Table):
            if not in_contents:
                sc.add(table_to_text(docx_table_rows(item)))
            continue
        text = item.text.strip()
        if text == "":
            continue
        style = item.style.name if item.style is not None else ""
        if style == "Heading 1" and text == "Contents":
            in_contents = True                        # skip the table of contents
            continue
        if style.startswith("Heading"):
            in_contents = False
            if style == "Heading 1":
                sc.new_chapter(text)
            else:
                sc.new_section(text)
            continue
        if in_contents:
            continue
        if re.match(r"^Part [ABC] - ", text):
            sc.new_part(text)
            continue
        if style.startswith("List"):
            text = "- " + text                        # keep bullet points visible
        sc.add(text)
    sc.flush()
    return sc.sections


def main():
    start = time.time()
    files = sorted(p for p in DATA_FOLDER.rglob("*") if p.suffix.lower() in (".pdf", ".docx"))
    print(f"Found {len(files)} files (this takes about 7 minutes because of PDF tables)\n")
    all_sections = []
    for path in files:
        sections = read_pdf(path) if path.suffix.lower() == ".pdf" else read_docx(path)
        print(f"{path.name:<35} -> {len(sections):>4} sections", flush=True)
        all_sections.extend(sections)
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for s in all_sections:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\nTotal sections: {len(all_sections)}  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
```

New Python things:

- **`document.iter_inner_content()`** gives paragraphs **and** tables **in the order they appear** in the Word file. (`document.paragraphs` alone would skip all tables!)
- **`isinstance(item, docx.table.Table)`** checks "is this item a table?"
- **`re.match(r"^Part [ABC] - ", text)`** is a **regular expression**: "starts with `Part `, then A, B or C, then ` - `".
- **`read_pdf(path) if ... else read_docx(path)`** is a one-line if/else: pick the right reader for each file type.
- **`python-docx`** is the library for Word files. It's already installed in `ragenv` (import name: `docx`).

### B6. Run it and check

```bash
cd rag_chatbot\Step_1
..\..\ragenv\Scripts\python.exe ingestion_v2.py
```

**Real result** (about **7 minutes**):

```
Employee_Handbook.pdf               ->  177 sections
Leave_Policy.pdf                    ->  167 sections
Work_From_Home_Policy.docx          ->  134 sections
...
Notice_Period_Policy.docx           ->   52 sections
Resignation_Policy.pdf              ->   60 sections

Total sections: 1409
```

**Checklist:**

- [ ] **15 files** listed (9 PDF + 6 DOCX)
- [ ] One section of `sections.jsonl` has `"section": "4.5 Maternity Leave"`, `"version": "current"`, `"page": 12`
- [ ] Leave_Policy.pdf sections with `"version": "archived"` are on pages **38 to 46**, exactly Part B
- [ ] The Notice Period table appears as `G1: 45`, `G3: 60`, …

Version counts (real): **1,041 current**, **219 archived**, **149 reference** sections.

---

## Phase C: Better chunking (per section, whole lines, context header)

Three changes compared to Step 2:

| Change | Before | After |
|---|---|---|
| **What we chunk** | Whole pages | **Each section separately**, so a chunk never mixes two topics |
| **Where we cut** | After exactly 200 words, even mid-sentence or mid-table-row | **Only between lines**, so a table row is never cut in half |
| **Context header** | Nothing | Every chunk starts with **document | version | section** |

### The context header (important!)

Every chunk now starts with a line like:

```
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 4.5 Maternity Leave
A woman employee who has worked for at least 80 days ... is entitled to 26 weeks of paid maternity leave ...
```

or, for old rules:

```
Leave Policy | ARCHIVED old policy (version 3.0, 2025) - no longer applies | B4. Accrual and Pro-ration
...
```

This helps in **two** places:
1. **Search:** the header is part of the embedded text, so the chunk "knows" its topic and version. (Measured: questions about the 2025 rules improved from 2/3 to 3/3 thanks to the header.)
2. **The LLM** reads "ARCHIVED … no longer applies" and won't present old rules as current.

Save as `rag_chatbot/Step_2_Chunking/chunking_v2.py`:

```python
"""
CHUNKING V2: chunk each SECTION separately, never cut a line or table row,
and start every chunk with a context header (document | version | section).
"""
import json
from pathlib import Path

THIS_FOLDER = Path(__file__).parent                              # rag_chatbot/Step_2_Chunking
INPUT_FILE = THIS_FOLDER.parent / "Step_1" / "output" / "sections.jsonl"
OUTPUT_FILE = THIS_FOLDER / "output" / "chunks_v2.jsonl"

MAX_WORDS = 200        # body words per chunk
MIN_WORDS = 5          # skip almost-empty sections

VERSION_LABEL = {
    "current": "Current policy (version 4.0, effective 1 April 2026)",
    "archived": "ARCHIVED old policy (version 3.0, 2025) - no longer applies",
    "reference": "Reference",
}


def make_header(meta):
    title = Path(meta["source"]).stem.replace("_", " ")     # "Leave_Policy.pdf" -> "Leave Policy"
    return f"{title} | {VERSION_LABEL[meta['version']]} | {meta['section']}"


def pack_lines(lines, max_words):
    """Put whole lines into chunks of up to max_words. Repeat the last line as overlap."""
    chunks, current, count = [], [], 0
    for line in lines:
        n = len(line.split())
        if current and count + n > max_words:
            chunks.append(current)
            overlap = current[-1:] if len(current[-1].split()) + n <= max_words else []
            current, count = list(overlap), sum(len(l.split()) for l in overlap)
        current.append(line)
        count += n
    if current:
        chunks.append(current)
    return chunks


def chunk_section(section, section_no):
    meta = section["metadata"]
    lines = [l for l in section["text"].split("\n") if l.strip()]
    if sum(len(l.split()) for l in lines) < MIN_WORDS:
        return []
    header = make_header(meta)
    records = []
    for i, chunk_lines in enumerate(pack_lines(lines, MAX_WORDS)):
        records.append({
            "chunk_id": f"{meta['source']}_s{section_no}_c{i}",
            "text": header + "\n" + "\n".join(chunk_lines),
            "metadata": dict(meta, chunk_index=i),
        })
    return records


def main():
    sections = [json.loads(l) for l in open(INPUT_FILE, encoding="utf-8")]
    chunks = []
    for n, section in enumerate(sections):
        chunks.extend(chunk_section(section, n))
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Sections: {len(sections)} -> chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
```

**How `pack_lines` works**: it's like packing a suitcase. Keep adding **whole** lines until the next one doesn't fit (over 200 words), then close the suitcase and start a new one. The **last line** of the closed suitcase is copied into the new one (that's the overlap, like the 40 words in Step 2, but it never cuts a line). Tested with lines of 90, 90, 90 and 30 words:

```
chunk 1: a(90) b(90)
chunk 2: b(90) c(90)      ← "b" repeated as overlap
chunk 3: c(90) d(30)
```

**Run it:**

```bash
cd rag_chatbot\Step_2_Chunking
..\..\ragenv\Scripts\python.exe chunking_v2.py
```

**Real result:** `Sections: 1409 -> chunks: 1449` (chunk size: 20 to 219 words, 80 on average).

> **Why so many more chunks (1,449 vs 419)?** Each **section** is now its own chunk, and most sections are short (about 64 words). Smaller, single-topic chunks give **more precise** search.

---

## Phase D: Rebuild embeddings and the database

**No new code**, just 2 small changes in each of your existing Step 3 and Step 4 notebooks or scripts.

**Step 3 (embeddings):** change the two file names:

```python
INPUT_FILE = Path("../Step_2_Chunking/output/chunks_v2.jsonl")      # was chunks.jsonl
OUTPUT_FILE = OUTPUT_FOLDER / "embeddings_v2.jsonl"                 # was embeddings.jsonl
```

Takes about 2 to 3 minutes now (1,449 chunks).

**Step 4 (vector database):** change the input file and the collection name:

```python
INPUT_FILE = Path("../Step_3_Embeddings/output/embeddings_v2.jsonl")   # was embeddings.jsonl
COLLECTION_NAME = "technova_v2"                                         # was technova_policies
```

> **Why a new collection name?** Your **old** collection `technova_policies` stays in the database untouched. So you can always switch back and **compare** old vs new with the same evaluation script.

**Check:** `collection.count()` → **1449**.

---

## Phase E: Switch on the smarter retriever, and measure

In `retriever_v2.py`, change the two switches:

```python
COLLECTION_NAME = "technova_v2"     # was "technova_policies"
VERSION_FILTER = True               # was False
```

Run the evaluation again:

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe eval_retrieval.py
```

**Real result:**

```
type          found in top 4   MRR
fact          9/9              0.76
table         5/6              0.75
docx          6/6              1.00
old_version   3/3              0.61
ALL           23/24             0.80

Old (archived) chunks shown for current-rule questions: 0/82
Unanswerable questions where nothing was retrieved: 2/4

Misses (read these chunks yourself!):
  q15: Which grade is a Vice President?
```

### Before vs after

| Measure | Baseline | After | |
|---|---|---|---|
| Found in top 4 (all) | 17 / 24 | **23 / 24** | ✅ +6 |
| MRR | 0.60 | **0.80** | ✅ |
| DOCX questions | 0 / 6 | **6 / 6** (all ranked 1st) | ✅ |
| Table questions | 5 / 6 | 5 / 6 | (different miss: q10 fixed, q15 still missed) |
| Old chunks for current questions | 23 / 81 | **0 / 82** | ✅ |
| Old-rule questions | 3 / 3 | 3 / 3 | ✅ still works (filter is skipped when you ask about 2025) |

### What each change contributed (I tested them separately)

| Variant | Found | MRR | Old chunks |
|---|---|---|---|
| V2 chunks **without** header, with filter | 21/24 | 0.74 | 0 |
| V2 chunks **with** header, **no** filter | 22/24 | 0.73 | 25/83 |
| V2 chunks **with** header **and** filter | **22/24** → **23/24** after fixing q18's key | **0.76 → 0.80** | **0** |

- **The version filter** is what removes the old rules (25 → 0).
- **The context header** fixes questions about the old rules (2/3 → 3/3) and raises ranking quality.
- You need **both**.

> **Notice that MRR for `fact` went *down* (0.86 → 0.76).** The right chunk is still found, but sometimes at rank 2 instead of 1, because there are now more small chunks competing. That's an honest trade-off, and it's exactly why we measure **per type** and not only the total.

### The remaining miss (q15): read it!

```
Q: Which grade is a Vice President?
  0.657  Bonus_Increment_Policy.docx | 30.2 BI-02 - Promotion Nomination
  0.617  Bonus_Increment_Policy.docx | 7. Promotions
```

The right chunk (Employee Handbook grade table: `Grade: G9; Typical titles: Vice President / CXO`) exists, but scores below the promotion chunks. Meaning-based search struggles with **short lookups of exact words** ("Vice President" → "G9"). Phase G explains the fix (**hybrid search**).

### Should `MIN_SCORE` change?

| Question | Best score (v2) |
|---|---|
| Lowest **answerable** question (q15) | 0.657 |
| Capital of France | 0.466 ✅ below 0.60 |
| Chocolate cake | 0.504 ✅ below 0.60 |
| Pet dog in office | **0.620** ⚠️ above 0.60 |
| TechNova share price | **0.702** ⚠️ above 0.60 |

**Keep 0.60.** Raising it above 0.62 would start losing real answers (q15 is at 0.657). So "pet dog" and "share price" **will** reach the LLM, and the LLM must say "I don't know". **That's what the answer evaluation (Phase F) checks.**

---

## Phase F: The generator v2 and answer evaluation

### F1. Generator v2

Same as Step 6, but it uses `retriever_v2`, and **rule 3 explains the version header** to the LLM.

Save as `rag_chatbot/Step_6_Generation/generator_v2.py`:

```python
"""
GENERATOR V2: same as Step 6, but uses retriever_v2 and knows about ARCHIVED sources.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

THIS_FOLDER = Path(__file__).parent
RAG_FOLDER = THIS_FOLDER.parent
PROJECT_FOLDER = RAG_FOLDER.parent

MODEL_NAME = "gemini-3.5-flash-lite"
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

sys.path.append(str(RAG_FOLDER / "Step_5_Retriever"))
from retriever_v2 import retrieve, build_context, source_label   # noqa: E402

load_dotenv(PROJECT_FOLDER / ".env")
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(f"GEMINI_API_KEY not found. Put it in {PROJECT_FOLDER / '.env'}")
client = genai.Client(api_key=api_key)

SYSTEM_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
3. Each source starts with a line saying its document, version and section.
   "Current policy (version 4.0)" = the rules that apply now. "ARCHIVED old policy (version 3.0, 2025)" = old rules.
   Give the current rule. Only use ARCHIVED sources when the user asks about the old or 2025 rules, and then say clearly that it is the old rule.
4. After each fact, add the source number in square brackets, like [Source 1].
5. Keep the answer short and clear: a few sentences or a short list."""


def ask(question):
    found = retrieve(question)
    if not found:
        return NO_ANSWER, []
    user_message = f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}"
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text, found


def show_answer(answer, found):
    print("\nAnswer:")
    print(answer)
    if found:
        print("\nSources:")
        for i, chunk in enumerate(found, start=1):
            print(f"  [Source {i}] {source_label(chunk)}  (score {chunk['score']})")


if __name__ == "__main__":
    print(f"TechNova HR assistant v2 (model: {MODEL_NAME})")
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if question == "":
            break
        answer, found = ask(question)
        show_answer(answer, found)
```

Sources now look like this. For DOCX files there's no page number, so the **section** is the citation:

```
[Source 1: Leave_Policy.pdf, 4.5 Maternity Leave, page 12]
[Source 2: Notice_Period_Policy.docx, 2. Notice Period by Grade and Category]
```

### F2. Answer evaluation: 4 checks per question

Retrieval evaluation tells you whether the **right chunks** reached the LLM. Answer evaluation tells you whether the **final answer** is good:

| Check | How | Catches |
|---|---|---|
| **correct** (text check) | Does the answer contain the expected text (e.g. `26 weeks`)? | Wrong facts. Free and exact, but strict |
| **judge** | Gemini acts as a **strict teacher** and answers PASS/FAIL | Right answers in **different words** ("eighteen days") |
| **cited** | Does the answer contain `[Source`? | Answers without proof |
| **honest** | For unanswerable questions: does it say "I could not find this…"? | **Hallucination** (made-up answers) |

> **"LLM-as-a-judge"** (using an LLM to grade answers) is a common industry technique. It isn't perfect, since the judge can also make mistakes. That's why we keep the simple **text check** next to it. When the two **disagree**, read the answer yourself.

Save as `rag_chatbot/Step_7_Improve_and_Evaluate/eval_answers.py`:

```python
"""
ANSWER EVALUATION (uses Gemini: needs your API key, takes a few minutes)
For each test question, check the FINAL answer:
  1. correct   - contains the expected fact (simple text check)
  2. judge     - Gemini, acting as a strict teacher, says PASS/FAIL (catches "eighteen" vs "18")
  3. cited     - the answer contains [Source N]
  4. honest    - for unanswerable questions, the bot says it doesn't know
"""
import json
import sys
import time
from pathlib import Path

THIS_FOLDER = Path(__file__).parent
sys.path.append(str(THIS_FOLDER.parent / "Step_6_Generation"))
from generator_v2 import ask, client, MODEL_NAME, NO_ANSWER   # noqa: E402

TEST_FILE = THIS_FOLDER / "test_set.json"
PAUSE_SECONDS = 5          # wait between Gemini calls, to stay under the free-tier limit

JUDGE_PROMPT = """You are a strict teacher grading an HR chatbot.
Question: {question}
The correct answer must include: {expected}
Chatbot answer: {answer}

Does the chatbot answer give the correct information (different wording is fine)?
Reply with exactly one word: PASS or FAIL."""


def judge(question, expected, answer):
    prompt = JUDGE_PROMPT.format(question=question, expected=expected, answer=answer)
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return "PASS" in response.text.upper()


def main():
    tests = json.load(open(TEST_FILE, encoding="utf-8"))
    results = []

    for t in tests:
        answer, found = ask(t["question"])
        time.sleep(PAUSE_SECONDS)
        row = {"id": t["id"], "type": t["type"], "question": t["question"], "answer": answer}

        if t["type"] == "unanswerable":
            row["honest"] = NO_ANSWER.lower() in answer.lower()
            mark = "[OK]" if row["honest"] else "[X] "
            print(f"{mark} honest  | {t['id']} {t['question']}")
        else:
            row["correct"] = t["answer_contains"].lower() in answer.lower()
            row["judge"] = judge(t["question"], t["answer_contains"], answer)
            row["cited"] = "[source" in answer.lower()
            time.sleep(PAUSE_SECONDS)
            marks = " ".join(("[OK]" if row[k] else "[X] ") + k for k in ["correct", "judge", "cited"])
            print(f"{marks} | {t['id']} {t['question']}")
        results.append(row)

    answerable = [r for r in results if r["type"] != "unanswerable"]
    unanswerable = [r for r in results if r["type"] == "unanswerable"]
    print("\n=== SCORE ===")
    print(f"Correct (text check): {sum(r['correct'] for r in answerable)}/{len(answerable)}")
    print(f"Correct (judge):      {sum(r['judge'] for r in answerable)}/{len(answerable)}")
    print(f"Cited sources:        {sum(r['cited'] for r in answerable)}/{len(answerable)}")
    print(f"Honest 'don't know':  {sum(r['honest'] for r in unanswerable)}/{len(unanswerable)}")

    json.dump(results, open(THIS_FOLDER / "answer_results.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\nAll answers saved to answer_results.json: read the [X] ones!")


if __name__ == "__main__":
    main()
```

> **Why `[OK]` and `[X]` instead of ✅ ❌?** While testing, the script **crashed** on Windows with `UnicodeEncodeError` when printing ❌. The Windows terminal can't always print emoji. Plain text always works.

**Run it:**

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe eval_answers.py
```

It makes about **50 Gemini calls** (26 answers + 24 judge calls; "capital of France" and "chocolate cake" don't call Gemini at all), with 5-second pauses: about **5 minutes**. If you see `429` / `RESOURCE_EXHAUSTED`, set `PAUSE_SECONDS = 10` and run it again.

**What I tested (without your key):** the whole script, with a fake Gemini that returns fixed text, to check that every part runs, the scores add up and `answer_results.json` is saved. **The real scores need your key.** Write them down. They're your answer-quality baseline.

**How to read the results:**

| You see | It means | What to do |
|---|---|---|
| `[X] correct [OK] judge` | Probably right, different wording | Read it. If right, the text check was too strict |
| `[OK] correct [X] judge` | The judge disagrees | Read it, because the judge may be wrong |
| `[X] cited` | Answer without a source | Make rule 4 stricter |
| `[X] honest` for **pet dog** or **share price** | **Hallucination**: the bot made something up | Most important to fix: make rule 2 stricter, then re-run |

---

## Phase G: What's next (remaining problems, in order)

After this guide, these are the **real** remaining issues, from the measurements:

| # | Problem | Evidence | Fix | Difficulty |
|---|---|---|---|---|
| 1 | **Hallucination risk** on "pet dog" / "share price" | Their scores (0.62, 0.70) pass `MIN_SCORE` | Check `eval_answers.py`. If the LLM invents answers, make rule 2 stricter | 🟢 Prompt change |
| 2 | **Exact-word lookups** (q15: "Vice President" → G9) | Right chunk not in top 4 | **Hybrid search**: combine meaning search with **keyword search** (e.g. the `rank_bm25` library) | 🟡 Medium |
| 3 | **"Is this about old rules?" is guessed from keywords** | "What *was* the rule before April?" has none of the words | Ask the LLM to classify the question, or search both and let the LLM decide | 🟡 Medium |
| 4 | **Excel files** (3 workbooks: salaries, holidays, overtime) | Not ingested yet | Small sheets → table rows (same `table_to_text`). Big registers → a database + **text-to-SQL** for calculations | 🔴 Bigger |
| 5 | **Bigger test set** | 28 questions is a start | Add 2 to 3 questions **per document**, including tricky wording. Add every question the bot gets **wrong** in real use | 🟢 Ongoing |
| 6 | **Re-ranking** | `fact` MRR dropped 0.86 → 0.76 | A second model re-orders the top 10 chunks (e.g. a cross-encoder) | 🟡 Medium |
| 7 | **Web interface + conversation memory** | Product features | Streamlit chat page, keep the last few messages | 🟡 Medium |

**Suggested order:** 1 → 5 → 2 → 4 → 7. And after **every** change:

```
1. eval_retrieval.py   (free, 30 seconds)
2. eval_answers.py     (only after big changes, about 5 minutes)
3. Compare with your last numbers. Better → keep. Worse → undo.
```

---

## Final checklist

- [ ] **Phase A:** `test_set.json`, `retriever_v2.py` (baseline mode), `eval_retrieval.py` → baseline **17/24, MRR 0.60**
- [ ] **Phase B:** `ingestion_v2.py` → **1409 sections** from **15 files**
- [ ] **Phase C:** `chunking_v2.py` → **1449 chunks**, each starting with a header line
- [ ] **Phase D:** Step 3 → `embeddings_v2.jsonl`, Step 4 → collection `technova_v2` with **1449** chunks
- [ ] **Phase E:** switches on → **23/24, MRR 0.80, 0 old chunks**
- [ ] **Phase F:** `generator_v2.py` works in the terminal, and `eval_answers.py` gives your answer scores
- [ ] You **read** every miss and every `[X]`, and agree or disagree with it

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Evaluation** | Measuring how good the system is, with numbers, on a fixed test set. |
| **Test set / golden set** | Questions with known correct answers, used like an exam. |
| **Baseline** | The score **before** a change. Everything is compared to it. |
| **Hit rate (found in top K)** | How often the right chunk is among the K chunks the LLM reads. |
| **MRR** | Mean Reciprocal Rank: the average of 1/rank. 1.0 = the right chunk is always first. |
| **LLM-as-a-judge** | Using an LLM to grade another LLM's answers. |
| **Hallucination** | The LLM confidently making something up. |
| **Section-aware chunking** | Cutting documents at headings, so each chunk is one topic. |
| **Context header** | A first line on each chunk saying document, version and section. |
| **Version filter** | A database filter that hides old (archived) rules. |
| **Ablation** | Testing a system with one part removed, to see how much that part helps. |
| **Hybrid search** | Meaning search + keyword search combined. |
| **Regression** | When a change makes something **worse**. Evaluation catches it. |
| **`$ne`** | ChromaDB filter operator meaning "not equal". |
