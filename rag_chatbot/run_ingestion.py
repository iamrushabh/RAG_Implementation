"""
Run:  python run_ingestion.py

  Step 1  ingestion.py  -> output/sections.jsonl
  Step 2  chunking.py   -> output/chunks.jsonl   (input for the embedding step)
"""
import json
import statistics
from collections import Counter

import config
from chunking import chunk_sections
from ingestion import ingest_directory


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    print(f"\nSTEP 1: Ingesting files from\n  {config.DATA_DIR}\n")
    sections = ingest_directory()
    save_jsonl(sections, config.SECTIONS_FILE)
    print(f"\n  -> {len(sections)} sections saved to {config.SECTIONS_FILE.name}")

    print("\nSTEP 2: Chunking")
    chunks = chunk_sections(sections)
    save_jsonl(chunks, config.CHUNKS_FILE)
    tokens = [c["metadata"]["tokens"] for c in chunks]
    print(f"  -> {len(chunks)} chunks saved to {config.CHUNKS_FILE.name}")
    print(f"     tokens per chunk: min {min(tokens)}, median {int(statistics.median(tokens))}, max {max(tokens)}")

    print("\nChunks per file:")
    for src, n in sorted(Counter(c["metadata"]["source"] for c in chunks).items()):
        print(f"  {src:<40} {n:>5}")
    print("\nChunks per policy part:")
    for part, n in sorted(Counter(c["metadata"]["part"] for c in chunks).items()):
        print(f"  Part {part}: {n:>5}")

    split_records = sum(1 for c in chunks
                        if c["metadata"].get("sheet_type") == "register" and c["metadata"]["chunk_count"] > 1)
    print(f"\nSanity check - register records cut across chunks: {split_records} (should be 0)")


if __name__ == "__main__":
    main()
