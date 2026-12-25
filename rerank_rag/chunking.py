"""
STEP 2: CHUNKING = cut the text into small pieces, WITHOUT cutting lines.

The naive version cut every 200 words, even in the middle of a table row.
Here we pack WHOLE LINES into a chunk until it reaches about 150 words.
A table row is one line, so a row is never cut in half.

Each chunk also starts with the document name, so the chunk makes sense on its own.
The last line of a chunk is repeated at the start of the next one (the "overlap").
Table-of-contents lines (". . . . . 12") are skipped: they match many questions but answer none.

Run it on its own to see the chunks:
    python chunking.py
"""
from ingestion import load_documents

MAX_WORDS = 150     # a chunk stops growing when it reaches this many words


def pack_lines(lines):
    """Put whole lines together into groups of up to MAX_WORDS words."""
    groups = []
    current = []
    for line in lines:
        words_now = sum(len(l.split()) for l in current)
        if current and words_now + len(line.split()) > MAX_WORDS:
            groups.append(current)
            current = [current[-1]]                      # overlap: repeat the last line
        current.append(line)
    if current:
        groups.append(current)
    return groups


def chunk_documents(documents):
    """Cut every page into chunks, and remember where each chunk came from."""
    chunks = []
    for doc in documents:
        title = doc["source"].rsplit(".", 1)[0].replace("_", " ")     # "Leave_Policy.pdf" -> "Leave Policy"
        lines = [line for line in doc["text"].split("\n") if line.strip() and ". . ." not in line]
        for number, group in enumerate(pack_lines(lines)):
            chunks.append({
                "id": f"{doc['source']}_page{doc['page']}_chunk{number}",
                "text": title + "\n" + "\n".join(group),
                "source": doc["source"],
                "page": doc["page"],
            })
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(f"\nMade {len(chunks)} chunks")
    table_chunk = next((c for c in chunks if "Annual entitlement:" in c["text"]), chunks[0])
    print("\nExample chunk with a table:", table_chunk["id"], "\n")
    print(table_chunk["text"])
