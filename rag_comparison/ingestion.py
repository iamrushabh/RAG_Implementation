"""
STEP 1: INGESTION = read the documents (the SAME for all 3 RAG methods).

Reads every PDF, Word and Excel file. Tables are read properly:
each table row becomes one line that carries its column names:

    Leave type | Annual entitlement | Carry forward          (a table)
    Casual Leave (CL) | 8 days | No

    ->  Leave type: Casual Leave (CL); Annual entitlement: 8 days; Carry forward: No

So a row still makes sense on its own, even when it ends up alone in a chunk.

Reading the PDF tables takes about 5 minutes, so the result is saved once in
output/documents.json and reused next time. Delete that file to read again.

Run it on its own to see what it reads:
    python ingestion.py
"""
import json
from datetime import date
from pathlib import Path

import docx       # reads Word files   (pip install python-docx, version 1.0 or newer)
import openpyxl   # reads Excel files  (pip install openpyxl)
import pymupdf    # reads PDF files    (pip install pymupdf)

DATA_FOLDER = Path(__file__).parent.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
SAVED_FILE = Path(__file__).parent / "output" / "documents.json"   # the text, saved after the first read


# ---------------------------------------------------------------
# Tables -> lines (used for both PDF and Word)
# ---------------------------------------------------------------
def clean(cell):
    """Empty cells become "", and extra spaces or line breaks are removed."""
    return " ".join(str(cell or "").split())


def table_to_text(rows):
    """A table (list of rows) -> one self-describing line per row."""
    rows = [[clean(cell) for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]            # drop empty rows
    if not rows:
        return ""

    lines = []
    if len(rows[0]) == 1:                               # 1 column: a note box -> keep the text
        lines = [row[0] for row in rows]
    elif len(rows[0]) == 2:                             # 2 columns: label + value
        lines = [f"{row[0]}: {row[1]}" for row in rows]
    else:                                               # 3+ columns: the first row is the header
        header = rows[0]
        for row in rows[1:]:
            parts = [f"{name}: {value}" for name, value in zip(header, row) if value]
            lines.append("; ".join(parts))
    return "\n".join(lines)


# ---------------------------------------------------------------
# PDF
# ---------------------------------------------------------------
def is_inside(box, table_box):
    """True if the middle of a text box is inside a table's area."""
    middle_x = (box[0] + box[2]) / 2
    middle_y = (box[1] + box[3]) / 2
    return table_box[0] <= middle_x <= table_box[2] and table_box[1] <= middle_y <= table_box[3]


def read_pdf_page(page):
    """One page -> its text, with each table turned into lines, in reading order."""
    tables = page.find_tables().tables
    pieces = []                                         # (position from the top, text)

    for table in tables:                                # 1. each table, at its top position
        pieces.append((table.bbox[1], table_to_text(table.extract())))

    for block in page.get_text("blocks"):               # 2. normal text, skipping table text
        box, text = block[:4], block[4]
        if not any(is_inside(box, table.bbox) for table in tables):
            pieces.append((box[1], text.strip()))

    pieces.sort(key=lambda piece: piece[0])             # 3. top to bottom
    return "\n".join(text for _, text in pieces if text)


def read_pdf(path):
    """One PDF -> one record per page."""
    pages = []
    pdf = pymupdf.open(path)
    for page_number, page in enumerate(pdf, start=1):
        text = read_pdf_page(page)
        if text:
            pages.append({"text": text, "source": path.name, "page": page_number})
    pdf.close()
    return pages


# ---------------------------------------------------------------
# Word
# ---------------------------------------------------------------
def read_docx(path):
    """One Word file -> one record. Paragraphs and tables are kept in reading order."""
    document = docx.Document(path)
    lines = []
    for item in document.iter_inner_content():          # paragraphs AND tables, in order
        if isinstance(item, docx.table.Table):
            rows = [[cell.text for cell in row.cells] for row in item.rows]
            lines.append(table_to_text(rows))
        elif item.text.strip():
            lines.append(item.text.strip())
    return [{"text": "\n".join(lines), "source": path.name, "page": 1}]


# ---------------------------------------------------------------
# Excel
# ---------------------------------------------------------------
# Only these sheets are read: they hold company RULES (tax slabs, holidays, ...).
# The other sheets are registers with employee names and IDs. Personal data
# must never go into a chatbot, so those sheets are skipped on purpose.
POLICY_SHEETS = {
    "Salary_Structure.xlsx": ["Assumptions", "Grades", "PT_Slabs", "Tax_Slabs", "Structure_Comparison"],
    "Holiday_and_Overtime_Policy.xlsx": ["Holiday_Calendar", "Optional_Holidays", "Holiday_Summary", "OT_Rules"],
    "Full_and_Final_Settlement.xlsx": ["Assumptions"],
}


def cell_to_text(cell):
    """One Excel cell -> text, written the way a person reads it."""
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, date):                                   # 2026-04-03 -> 3 April 2026
        return f"{value.day} {value:%B %Y}"
    if isinstance(value, (int, float)) and "%" in cell.number_format:
        return f"{value * 100:g}%"                                # 0.2 -> 20%
    if isinstance(value, float) and value.is_integer():
        return str(int(value))                                    # 1400.0 -> 1400
    return str(value)


def read_excel(path):
    """One Excel file -> one record per policy sheet."""
    workbook = openpyxl.load_workbook(path, data_only=True)       # data_only = results, not formulas
    records = []
    for number, sheet_name in enumerate(POLICY_SHEETS.get(path.name, []), start=1):
        rows = [[cell_to_text(cell) for cell in row] for row in workbook[sheet_name].iter_rows()]
        text = f"Sheet: {sheet_name.replace('_', ' ')}\n" + table_to_text(rows)
        records.append({"text": text, "source": path.name, "page": number})
    return records


def read_all_documents():
    """Read all PDF, Word and Excel files in the dataset folder."""
    documents = []
    for path in sorted(DATA_FOLDER.rglob("*")):
        if path.suffix == ".pdf":
            print("  reading", path.name, flush=True)   # PDF tables are slow: about 1 second per page
            documents += read_pdf(path)
        elif path.suffix == ".docx":
            documents += read_docx(path)
        elif path.suffix == ".xlsx":
            documents += read_excel(path)
    return documents


def load_documents():
    """The text of all documents: read from the saved file, or read the files the first time."""
    if SAVED_FILE.exists():
        return json.loads(SAVED_FILE.read_text(encoding="utf-8"))
    documents = read_all_documents()
    SAVED_FILE.parent.mkdir(exist_ok=True)
    SAVED_FILE.write_text(json.dumps(documents, ensure_ascii=False, indent=1), encoding="utf-8")
    return documents


if __name__ == "__main__":
    documents = load_documents()
    files = {doc["source"] for doc in documents}
    print(f"\nRead {len(files)} files -> {len(documents)} pages")

    table_lines = [line for doc in documents for line in doc["text"].split("\n") if ": " in line and "; " in line]
    print(f"Table rows found: {len(table_lines)}")
    print("Example row:", table_lines[0] if table_lines else "-")
