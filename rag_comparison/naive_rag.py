"""
METHOD 1: NAIVE RAG = fixed-size chunks + meaning search.

  Chunking : cut each page every 200 words (neighbouring chunks share 40 words)
  Search   : meaning search only (embeddings) -> top K

Simple and fast, but a chunk can cut a table row in half,
and meaning search can miss exact words like "G3" or "Form 16".

Try it:
    python naive_rag.py
"""
from ingestion import load_documents
from vector_store import all_chunks, get_collection, search_by_meaning

NAME = "Naive RAG"
SCORE_NAME = "similarity"   # what the score of a chunk means (0 = unrelated, 1 = same meaning)
CHUNK_SIZE = 200            # words per chunk
OVERLAP = 40                # words shared by two neighbouring chunks


# ---------------------------------------------------------------
# Chunking: every CHUNK_SIZE words
# ---------------------------------------------------------------
def split_text(text):
    """Cut one text into chunks of CHUNK_SIZE words."""
    words = text.split()
    step = CHUNK_SIZE - OVERLAP                      # each new chunk starts 160 words later
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + CHUNK_SIZE]))
        if start + CHUNK_SIZE >= len(words):         # the last chunk reached the end
            break
    return pieces


def make_chunks():
    """Cut every page into chunks, and remember where each chunk came from."""
    chunks = []
    for doc in load_documents():
        for number, text in enumerate(split_text(doc["text"])):
            chunks.append({
                "id": f"{doc['source']}_page{doc['page']}_chunk{number}",
                "text": text,
                "source": doc["source"],
                "page": doc["page"],
            })
    return chunks


collection = get_collection("naive", make_chunks)
CHUNKS = all_chunks(collection)


# ---------------------------------------------------------------
# Search: meaning only
# ---------------------------------------------------------------
def search(question, top_k=3):
    """The top_k chunks for a question, best first."""
    return [{**CHUNKS[chunk_id], "score": round(score, 3)}
            for chunk_id, score in search_by_meaning(collection, question, top_k)]


if __name__ == "__main__":
    for chunk in search("How many casual leaves do I get in a year?"):
        print(chunk["score"], chunk["source"], "|", chunk["text"][:120])
