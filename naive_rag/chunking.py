"""
STEP 2: CHUNKING = cut the text into small pieces.

Each page is cut into pieces of 200 words.
Neighbouring pieces share 40 words (the "overlap"),
so a sentence on the edge is not lost.

Run it on its own to see the chunks:
    python chunking.py
"""
from ingestion import load_documents

CHUNK_SIZE = 200    # words per chunk
OVERLAP = 40        # words shared by two neighbouring chunks


def split_text(text):
    """Cut one text into chunks of CHUNK_SIZE words."""
    words = text.split()
    step = CHUNK_SIZE - OVERLAP                      # each new chunk starts 160 words later
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_SIZE]))
        if start + CHUNK_SIZE >= len(words):         # the last chunk reached the end
            break
    return chunks


def chunk_documents(documents):
    """Cut every page into chunks, and remember where each chunk came from."""
    chunks = []
    for doc in documents:
        for number, text in enumerate(split_text(doc["text"])):
            chunks.append({
                "id": f"{doc['source']}_page{doc['page']}_chunk{number}",
                "text": text,
                "source": doc["source"],
                "page": doc["page"],
            })
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(f"Made {len(chunks)} chunks")
    print("\nExample chunk:", chunks[0]["id"], "\n")
    print(chunks[0]["text"])
