"""
STEP 3: RETRIEVER = HYBRID search + RE-RANKING.

The hybrid search often FINDS the right chunk, but puts it at place 4-20
instead of the top 3. So we add one more step that fixes the ORDER:

  1. Hybrid search (the same as hybrid_rag): meaning + keywords, joined with RRF
     -> the best 20 chunks ("candidates")
  2. Re-rank: a CrossEncoder model reads the question and each candidate TOGETHER
     and gives it a relevance score. Highest score first -> the top 3

Why not re-rank ALL chunks? The CrossEncoder reads one (question, chunk) pair
at a time, so it is slow. The fast hybrid search picks 20 candidates first.

Run it and ask questions:
    python retriever.py
"""
import re
from pathlib import Path

import chromadb                                                      # the vector database
from rank_bm25 import BM25Okapi                                      # the keyword search
from sentence_transformers import CrossEncoder, SentenceTransformer  # embeddings + re-ranker

from chunking import chunk_documents
from ingestion import load_documents

MODEL_NAME = "BAAI/bge-small-en-v1.5"                    # makes the embeddings
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"    # scores (question, chunk) pairs
DB_FOLDER = Path(__file__).parent / "chroma_db"
SEARCH_K = 20       # chunks taken from EACH search before joining
CANDIDATES = 20     # chunks given to the re-ranker
TOP_K = 3           # chunks given back in the end (the same as naive and hybrid, to compare fairly)

model = SentenceTransformer(MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL)
database = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = database.get_or_create_collection("rerank_rag", configuration={"hnsw": {"space": "cosine"}})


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
# Step 1: hybrid search (the same as hybrid_rag)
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


# ---------------------------------------------------------------
# Step 2: re-rank (NEW)
# ---------------------------------------------------------------
def rerank(question, chunk_ids):
    """Score each (question, chunk) pair with the CrossEncoder. Highest score first.

    The scores are raw model outputs: they can be negative. Only the ORDER matters.
    """
    pairs = [(question, CHUNKS[chunk_id]["text"]) for chunk_id in chunk_ids]
    scores = reranker.predict(pairs)
    best_first = sorted(zip(scores, chunk_ids), reverse=True)
    return [(chunk_id, float(score)) for score, chunk_id in best_first]


def search(question, top_k=TOP_K):
    """Hybrid search -> 20 candidates -> re-rank -> top_k chunks."""
    candidates = join_with_rrf(search_by_meaning(question), search_by_keywords(question))[:CANDIDATES]
    ranked = rerank(question, candidates)
    return [{**CHUNKS[chunk_id], "score": round(score, 2)} for chunk_id, score in ranked[:top_k]]


if __name__ == "__main__":
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if not question:
            break
        for number, chunk in enumerate(search(question), start=1):
            print(f"\n[{number}] {chunk['source']}, page {chunk['page']}  (re-rank score {chunk['score']})")
            print(chunk["text"][:300], "...")
