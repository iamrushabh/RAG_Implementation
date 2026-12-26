"""
METHOD 2: HYBRID RAG = whole-line chunks + meaning search + keyword search.

  Chunking : pack WHOLE LINES into chunks of up to 150 words, so a table row
             is never cut in half. Each chunk starts with the document name.
  Search   : 1. meaning search  (embeddings)  -> finds the same idea in other words
             2. keyword search  (BM25)        -> finds exact words like "G3", "Form 16"
             3. join both lists with RRF (Reciprocal Rank Fusion):
                each chunk gets 1 / (60 + place) points from each list. Most points wins.

Try it:
    python hybrid_rag.py
"""
import re

from rank_bm25 import BM25Okapi   # the keyword search

from ingestion import load_documents
from vector_store import all_chunks, get_collection, search_by_meaning

NAME = "Hybrid RAG"
SCORE_NAME = "RRF points"   # what the score of a chunk means (more = better)
MAX_WORDS = 150             # a chunk stops growing when it reaches this many words
SEARCH_K = 20               # chunks taken from EACH search before joining


# ---------------------------------------------------------------
# Chunking: whole lines
# ---------------------------------------------------------------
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


def make_chunks():
    """Cut every page into chunks of whole lines. Table-of-contents lines (". . . 12") are skipped."""
    chunks = []
    for doc in load_documents():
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


collection = get_collection("hybrid", make_chunks)
CHUNKS = all_chunks(collection)


# ---------------------------------------------------------------
# Keyword search (BM25)
# ---------------------------------------------------------------
def to_words(text):
    """'Casual Leave (CL): 8 days' -> ['casual', 'leave', 'cl', '8', 'days']"""
    return re.findall(r"[a-z0-9]+", text.lower())


ALL_IDS = list(CHUNKS)
bm25 = BM25Okapi([to_words(CHUNKS[chunk_id]["text"]) for chunk_id in ALL_IDS])


def search_by_keywords(question):
    """The best SEARCH_K chunk ids by keyword score (only chunks that share a word)."""
    scores = bm25.get_scores(to_words(question))
    best_first = sorted(zip(scores, ALL_IDS), reverse=True)
    return [chunk_id for score, chunk_id in best_first[:SEARCH_K] if score > 0]


# ---------------------------------------------------------------
# Join the two lists with RRF
# ---------------------------------------------------------------
def join_with_rrf(*lists):
    """Reciprocal Rank Fusion: each chunk gets 1 / (60 + place) points from each list.
    Gives [(chunk id, points)], most points first."""
    points = {}
    for ids in lists:
        for place, chunk_id in enumerate(ids, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
    return sorted(points.items(), key=lambda item: item[1], reverse=True)


def hybrid_candidates(question):
    """Meaning search + keyword search, joined with RRF: [(chunk id, points)], best first."""
    meaning_ids = [chunk_id for chunk_id, _ in search_by_meaning(collection, question, SEARCH_K)]
    return join_with_rrf(meaning_ids, search_by_keywords(question))


def search(question, top_k=3):
    """The top_k chunks for a question, best first."""
    return [{**CHUNKS[chunk_id], "score": round(points, 4)}
            for chunk_id, points in hybrid_candidates(question)[:top_k]]


if __name__ == "__main__":
    for chunk in search("How many casual leaves do I get in a year?"):
        print(chunk["score"], chunk["source"], "|", chunk["text"][:120].replace("\n", " "))
