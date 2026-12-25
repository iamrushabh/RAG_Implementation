"""
STEP 3: RETRIEVER = HYBRID search (meaning + keywords).

The naive version only searched by MEANING. That misses exact words
like "G3", "Form 16" or "TN-HR-POL-002". So we run TWO searches:

  1. Meaning search  (embeddings in Chroma)  -> finds the same idea in other words
  2. Keyword search  (BM25)                  -> finds the exact words
  3. Join the two lists with RRF (Reciprocal Rank Fusion):
     each chunk gets 1 / (60 + place) points from each list. Most points wins.

Run it and ask questions:
    python retriever.py
"""
import re
from pathlib import Path

import chromadb                                        # the vector database
from rank_bm25 import BM25Okapi                        # the keyword search  (pip install rank-bm25)
from sentence_transformers import SentenceTransformer  # makes the embeddings

from chunking import chunk_documents
from ingestion import load_documents

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_FOLDER = Path(__file__).parent / "chroma_db"
SEARCH_K = 20       # chunks taken from EACH search before joining
TOP_K = 3           # chunks given back in the end (the same as the naive version, to compare fairly)

model = SentenceTransformer(MODEL_NAME)
database = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = database.get_or_create_collection("hybrid_rag", configuration={"hnsw": {"space": "cosine"}})


def build_index():
    """Read -> chunk -> embed -> save. Only needed once."""
    chunks = chunk_documents(load_documents())
    texts = [chunk["text"] for chunk in chunks]

    print(f"Making embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks],
    )
    print("Saved in", DB_FOLDER)


if collection.count() == 0:                             # first time: build the database
    build_index()


# ---------------------------------------------------------------
# Keyword search (BM25) needs all the chunk texts in memory
# ---------------------------------------------------------------
def to_words(text):
    """'Casual Leave (CL): 8 days' -> ['casual', 'leave', 'cl', '8', 'days']"""
    return re.findall(r"[a-z0-9]+", text.lower())


everything = collection.get()                           # all chunks from Chroma
CHUNKS = {
    chunk_id: {"text": text, "source": info["source"], "page": info["page"]}
    for chunk_id, text, info in zip(everything["ids"], everything["documents"], everything["metadatas"])
}
ALL_IDS = list(CHUNKS)
bm25 = BM25Okapi([to_words(CHUNKS[chunk_id]["text"]) for chunk_id in ALL_IDS])


# ---------------------------------------------------------------
# The 2 searches, and joining them
# ---------------------------------------------------------------
def search_by_meaning(question):
    question_embedding = model.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[question_embedding], n_results=SEARCH_K)
    return results["ids"][0]                            # chunk ids, best first


def search_by_keywords(question):
    scores = bm25.get_scores(to_words(question))
    best_first = sorted(zip(scores, ALL_IDS), reverse=True)
    return [chunk_id for score, chunk_id in best_first[:SEARCH_K] if score > 0]


def join_with_rrf(*lists):
    """Reciprocal Rank Fusion: each chunk gets 1 / (60 + place) points from each list."""
    points = {}
    for ids in lists:
        for place, chunk_id in enumerate(ids, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
    return sorted(points, key=points.get, reverse=True)


def search(question, top_k=TOP_K):
    """Hybrid search: meaning + keywords, joined with RRF."""
    best_ids = join_with_rrf(search_by_meaning(question), search_by_keywords(question))
    return [CHUNKS[chunk_id] for chunk_id in best_ids[:top_k]]


if __name__ == "__main__":
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if not question:
            break
        for number, chunk in enumerate(search(question), start=1):
            print(f"\n[{number}] {chunk['source']}, page {chunk['page']}")
            print(chunk["text"][:300], "...")
