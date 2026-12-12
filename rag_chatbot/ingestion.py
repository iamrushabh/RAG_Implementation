"""
STEP 1 - DATA INGESTION
=======================
Reads every PDF, DOCX and XLSX file and turns it into a list of "sections".

A section = one heading + the text under it + metadata, e.g.
    {
        "text": "Up to 5 working days of paid leave are granted ...",
        "metadata": {
            "source": "Leave_Policy.pdf",
            "category": "HR Policies",
            "doc_id": "TN-HR-POL-002",
            "section": "4.9 Bereavement Leave",
            "part": "A",                     # A = current, B = archived, C = reference
            "policy_version": "4.0 (current, effective 1 April 2026)",
            "page": 13,
            ...
        }
    }

Why sections and not raw pages?
  * Policies are organised by headings. Keeping a heading with its text
    gives much better retrieval than cutting at arbitrary page breaks.
  * Each document has Part A (current v4.0 rules) and Part B (archived v3.0
    rules) with DIFFERENT numbers (e.g. casual leave 8 days vs 7 days).
    Tagging every section with its part/version lets the chatbot answer
    with the current rule by default and the old one only when asked.
"""
from __future__ import annotations

import re
from datetime import datetime, date
from pathlib import Path

import docx                      # python-docx
import fitz                      # PyMuPDF
import openpyxl
import tiktoken
from docx.table import Table
from docx.text.paragraph import Paragraph

import config

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
_enc = tiktoken.get_encoding(config.TOKENIZER_ENCODING)

PART_VERSION = {
    "A": "4.0 (current, effective 1 April 2026)",
    "B": "3.0 (archived, 1 April 2025 - 31 March 2026)",
    "C": "reference (version comparison, glossary, contacts)",
    "0": "document control",
}

DOC_ID_RE = re.compile(r"\bTN-[A-Z]{2,4}-[A-Z]{3}-\d{3}\b")
PART_RE = re.compile(r"^Part\s+([ABC])\b", re.IGNORECASE)
DOT_LEADER_RE = re.compile(r"^[\s.]*\d*\s*$")          # " .  .  .  . 44"
PDF_HEADER_RE = re.compile(
    r"^(TechNova Solutions Pvt\. Ltd\.\s+\|.*|TN-[A-Z]+-[A-Z]+-\d+\s+\|.*|"
    r"Internal\. Uncontrolled when printed\.|Page \d+)$"
)


def category_from_folder(folder_name: str) -> str:
    """'2_Payroll_and_Compensation' -> 'Payroll and Compensation'"""
    return re.sub(r"^\d+_", "", folder_name).replace("_", " ")


def clean_text(text: str) -> str:
    """Normalise whitespace without destroying paragraph breaks."""
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def table_to_markdown(rows: list[list[str]]) -> str:
    """Convert a list of rows into a markdown table (LLMs read these well)."""
    rows = [[(c or "").replace("\n", " ").replace("|", "/").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def fmt_value(v) -> str:
    """Make Excel values human readable (dates, percentages stay simple)."""
    if v is None:
        return ""
    if isinstance(v, (datetime, date)):
        return v.strftime("%d %b %Y")
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


class SectionBuilder:
    """
    Collects text while we walk through a document and cuts a new section
    every time a heading appears. Keeps track of the current Part (A/B/C).
    """

    def __init__(self, base_meta: dict):
        self.base_meta = base_meta
        self.sections: list[dict] = []
        self.part = "0"                 # before Part A = document control
        self.chapter = ""               # e.g. "4. Leave Types and Entitlements"
        self.heading = "Document header"
        self.page = 1
        self.buffer: list[str] = []
        self.start_page = 1

    def new_heading(self, heading: str, level: int, page: int | None = None):
        self.flush()
        heading = heading.strip()
        m = PART_RE.match(heading)
        if m:
            self.part = m.group(1).upper()
        if level == 1:
            self.chapter = heading
        self.heading = heading
        self.start_page = page or self.page

    def add(self, text: str, page: int | None = None):
        if page:
            self.page = page
        if text and text.strip():
            if not self.buffer:
                self.start_page = page or self.page
            self.buffer.append(text.strip())

    def flush(self):
        text = clean_text("\n".join(self.buffer))
        self.buffer = []
        if not text:
            return
        meta = dict(self.base_meta)
        meta.update(
            part=self.part,
            policy_version=PART_VERSION[self.part],
            chapter=self.chapter,
            section=self.heading,
        )
        if meta.get("file_type") == "pdf":
            meta["page"] = self.start_page
        self.sections.append({"text": text, "metadata": meta})


# ----------------------------------------------------------------------------
# PDF loader (PyMuPDF)
# ----------------------------------------------------------------------------
def load_pdf(path: Path, base_meta: dict) -> list[dict]:
    """
    * Tables are detected and converted to markdown (pypdf would flatten
      them to one cell per line and lose which value belongs to which row).
    * Headings are detected from font: bold and >= 11.5pt.
    * Repeating page headers/footers and Table-of-Contents pages are removed.
    """
    doc = fitz.open(path)
    sb = SectionBuilder(base_meta)

    first_page_text = doc[0].get_text()
    m = DOC_ID_RE.search(first_page_text)
    if m:
        sb.base_meta["doc_id"] = m.group(0)

    for page in doc:
        page_no = page.number + 1
        raw = page.get_text()

        # Skip Table-of-Contents pages (lots of " . . . . 12" dot leaders)
        if raw.count(" .  .  . ") >= 5:
            continue

        tables = page.find_tables().tables
        table_boxes = [fitz.Rect(t.bbox) for t in tables]
        tables_done = set()

        # Walk through text blocks top-to-bottom; drop tables in at their position
        blocks = sorted(page.get_text("dict")["blocks"], key=lambda b: (b["bbox"][1], b["bbox"][0]))
        for b in blocks:
            if "lines" not in b:
                continue                                   # image block
            brect = fitz.Rect(b["bbox"])
            inside = [i for i, r in enumerate(table_boxes) if r.intersects(brect)]
            if inside:
                i = inside[0]
                if i not in tables_done:
                    tables_done.add(i)
                    sb.add(table_to_markdown(tables[i].extract()), page_no)
                continue

            for line in b["lines"]:
                text = "".join(s["text"] for s in line["spans"]).strip()
                if not text or PDF_HEADER_RE.match(text) or DOT_LEADER_RE.match(text):
                    continue
                span = line["spans"][0]
                is_bold = "Bold" in span["font"] or bool(span["flags"] & 16)
                size = span["size"]
                if is_bold and size >= 11.5:
                    sb.new_heading(text, level=1 if size >= 15 else 2, page=page_no)
                else:
                    sb.add(text, page_no)
    sb.flush()
    return _merge_wrapped_lines(sb.sections)


def _merge_wrapped_lines(sections: list[dict]) -> list[dict]:
    """
    PDF text comes line by line (hard-wrapped at the page width).
    Join lines into sentences/paragraphs, but keep markdown tables,
    bullets and 'Q.' FAQ lines on their own line.
    """
    for s in sections:
        out: list[str] = []
        for line in s["text"].split("\n"):
            starts_new = (
                not out
                or line.startswith(("|", "-", "•", "Q.", "A."))
                or out[-1].startswith("|")
                or out[-1].endswith((".", ":", "?"))
            )
            if starts_new:
                out.append(line)
            else:
                out[-1] = out[-1] + " " + line
        s["text"] = "\n".join(out)
    return sections


# ----------------------------------------------------------------------------
# DOCX loader (python-docx)
# ----------------------------------------------------------------------------
def _iter_docx_blocks(document):
    """Yield paragraphs and tables in the order they appear in the document."""
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


def load_docx(path: Path, base_meta: dict) -> list[dict]:
    document = docx.Document(path)
    sb = SectionBuilder(base_meta)
    in_toc = False

    for block in _iter_docx_blocks(document):
        if isinstance(block, Table):
            if in_toc:
                continue
            rows = []
            for r in block.rows:
                cells = []
                for c in r.cells:                    # merged cells repeat -> dedupe neighbours
                    if not cells or c.text != cells[-1]:
                        cells.append(c.text)
                rows.append(cells)
            sb.add(table_to_markdown(rows))
            continue

        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""

        if "doc_id" not in sb.base_meta and (m := DOC_ID_RE.search(text)):
            sb.base_meta["doc_id"] = m.group(0)

        # Table of contents: from the "Contents" heading until the next real heading
        if style == "Heading 1" and text.lower() == "contents":
            in_toc = True
            continue
        if style.startswith("Heading"):
            in_toc = False
            level = int(style.split()[-1]) if style.split()[-1].isdigit() else 2
            sb.new_heading(text, level=min(level, 2))
            continue
        if in_toc:
            continue

        # Part titles are plain paragraphs in these files
        if PART_RE.match(text) and len(text) < 80:
            sb.new_heading(text, level=1)
            continue

        if style.startswith("List"):
            text = "- " + text
        sb.add(text)

    sb.flush()
    return sb.sections


# ----------------------------------------------------------------------------
# XLSX loader (openpyxl)
# ----------------------------------------------------------------------------
def load_xlsx(path: Path, base_meta: dict) -> list[dict]:
    """
    data_only=True -> we read the VALUES Excel calculated, not the formulas
    (the files contain ~23,000 formulas such as '=ROUND(K2*...)').

    * Small sheets (rules, slabs, grade ranges) -> one markdown table.
    * Large sheets (employee registers) -> every row written as a
      "Column: value" record, a few rows per section, so one employee's
      data is never split across chunks.
    """
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sections: list[dict] = []

    for ws in wb.worksheets:
        rows = [[fmt_value(v) for v in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(r)]
        if not rows:
            continue
        meta = dict(base_meta, sheet=ws.title, section=f"Sheet: {ws.title}",
                    part="A", policy_version="workbook data")

        # README-like sheets: a single column of text
        if max(len([c for c in r if c]) for r in rows) <= 1:
            text = "\n".join(c for r in rows for c in r if c)
            if m := DOC_ID_RE.search(text):
                base_meta["doc_id"] = m.group(0)
                meta["doc_id"] = m.group(0)
            sections.append({"text": text, "metadata": meta})
            continue

        header_idx = _find_header_row(rows)
        preamble = rows[:header_idx]
        header = rows[header_idx]
        data = rows[header_idx + 1:]
        intro = " ".join(c for r in preamble for c in r if c)

        if len(data) <= config.EXCEL_REGISTER_ROW_THRESHOLD:
            text = (intro + "\n\n" if intro else "") + table_to_markdown([header] + data)
            sections.append({"text": text, "metadata": dict(meta, sheet_type="table")})
        else:
            # Pack whole records until the token budget is reached, so the
            # chunker never has to cut one employee's record in half.
            budget = config.CHUNK_SIZE_TOKENS - 60          # leave room for the context header
            first_row = header_idx + 2                      # Excel row number of the first data row
            batch, batch_tokens, batch_start = [], len(_enc.encode(intro)), first_row
            for offset, r in enumerate(data):
                record = "; ".join(f"{h}: {v}" for h, v in zip(header, r) if h and v != "")
                rec_tokens = len(_enc.encode(record)) + 1
                if batch and (batch_tokens + rec_tokens > budget or len(batch) >= config.EXCEL_ROWS_PER_CHUNK):
                    sections.append(_register_section(intro, batch, meta, batch_start, first_row + offset - 1))
                    batch, batch_tokens, batch_start = [], len(_enc.encode(intro)), first_row + offset
                batch.append(record)
                batch_tokens += rec_tokens
            if batch:
                sections.append(_register_section(intro, batch, meta, batch_start, first_row + len(data) - 1))
    wb.close()
    return sections


def _register_section(intro: str, records: list[str], meta: dict, first: int, last: int) -> dict:
    text = (f"{intro}\n" if intro else "") + "\n".join(records)
    return {"text": text, "metadata": dict(meta, sheet_type="register", rows=f"{first}-{last}")}


def _find_header_row(rows: list[list[str]]) -> int:
    """The header is the first row where most cells are filled with text."""
    width = max(len(r) for r in rows)
    for i, r in enumerate(rows[:10]):
        filled = [c for c in r if c]
        if len(filled) >= max(2, int(width * 0.6)) and all(not c.replace(".", "").isdigit() for c in filled):
            return i
    return 0


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".xlsx": load_xlsx}


def ingest_directory(data_dir: Path = config.DATA_DIR) -> list[dict]:
    all_sections: list[dict] = []
    files = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in config.SUPPORTED_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No supported files found in {data_dir}")

    for path in files:
        base_meta = {
            "source": path.name,
            "title": path.stem.replace("_", " "),
            "category": category_from_folder(path.parent.name),
            "file_type": path.suffix.lower().lstrip("."),
        }
        try:
            sections = LOADERS[path.suffix.lower()](path, base_meta)
        except Exception as exc:                       # one bad file must not stop the run
            print(f"  [ERROR] {path.name}: {exc}")
            continue
        doc_id = base_meta.get("doc_id", "")
        for s in sections:                             # back-fill doc_id found mid-document
            s["metadata"].setdefault("doc_id", doc_id)
        print(f"  [OK] {path.name:<40} {len(sections):>4} sections")
        all_sections.extend(sections)
    return all_sections
