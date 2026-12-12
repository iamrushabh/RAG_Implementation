"""
Central settings for the TechNova RAG chatbot.
Change values here instead of hunting through the code.
"""
from pathlib import Path

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / "TechNova_Employee_Chatbot_Dataset" / "TechNova_Employee_Chatbot_Dataset"
OUTPUT_DIR = PROJECT_ROOT / "output"
SECTIONS_FILE = OUTPUT_DIR / "sections.jsonl"   # result of ingestion (before chunking)
CHUNKS_FILE = OUTPUT_DIR / "chunks.jsonl"       # result of chunking (ready for embeddings)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}

# ---------- Chunking ----------
# Sizes are in TOKENS (what embedding models / LLMs actually count), not characters.
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 80
MIN_CHUNK_TOKENS = 15          # drop tiny fragments like a lone "Page 3"
TOKENIZER_ENCODING = "cl100k_base"

# ---------- Excel ----------
# Sheets with more rows than this are "registers" (employee-level data).
# They are converted one-row-per-record so a lookup like
# "What is TN-AMD-10001's net salary?" lands on exactly one chunk.
EXCEL_REGISTER_ROW_THRESHOLD = 40
EXCEL_ROWS_PER_CHUNK = 5            # upper limit; fewer if the token budget is reached first
