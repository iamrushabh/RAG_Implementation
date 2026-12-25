"""
STEP 1: INGESTION = read the documents.

Reads every PDF and Word file in the dataset folder,
and gives back their text as a list of "pages".

Run it on its own to see what it reads:
    python ingestion.py
"""
from pathlib import Path

import docx       # reads Word files   (pip install python-docx)
import pymupdf    # reads PDF files    (pip install pymupdf)

DATA_FOLDER = Path(__file__).parent.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"


def read_pdf(path):
    """One PDF -> one record per page."""
    pages = []
    pdf = pymupdf.open(path)
    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text().strip()
        if text:                                     # skip empty pages
            pages.append({"text": text, "source": path.name, "page": page_number})
    pdf.close()
    return pages


def read_docx(path):
    """One Word file -> one record (Word files have no real pages)."""
    document = docx.Document(path)
    lines = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    return [{"text": "\n".join(lines), "source": path.name, "page": 1}]


def load_documents():
    """Read all PDF and Word files in the dataset folder."""
    documents = []
    for path in sorted(DATA_FOLDER.rglob("*")):     # rglob = also look inside sub-folders
        if path.suffix == ".pdf":
            documents += read_pdf(path)
        elif path.suffix == ".docx":
            documents += read_docx(path)
    return documents


if __name__ == "__main__":
    documents = load_documents()
    files = {doc["source"] for doc in documents}
    print(f"Read {len(files)} files -> {len(documents)} pages")
    print("\nFirst page, first 300 characters:\n")
    print(documents[0]["text"][:300])
