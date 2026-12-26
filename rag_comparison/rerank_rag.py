"""
METHOD 3: RE-RANK RAG = hybrid search + re-ranking.

The hybrid search often FINDS the right chunk, but puts it at place 4-20.
So we add one more step that fixes the ORDER:

  1. Hybrid search (the same chunks and search as hybrid_rag.py) -> 20 candidates
  2. Re-rank: a CrossEncoder reads the question and each candidate TOGETHER
     and scores how well the chunk answers it. Highest score first -> top K

Why not re-rank ALL chunks? The CrossEncoder reads one (question, chunk) pair
at a time, so it is slow. The fast hybrid search picks 20 candidates first.

Try it:
    python rerank_rag.py
"""
from sentence_transformers import CrossEncoder

from hybrid_rag import CHUNKS, hybrid_candidates   # the same chunks and search as hybrid

NAME = "Re-rank RAG"
SCORE_NAME = "re-rank score"   # raw model output: can be negative, only the ORDER matters
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20                # chunks given to the re-ranker

reranker = CrossEncoder(RERANK_MODEL)


def search(question, top_k=3):
    """Hybrid search -> 20 candidates -> re-rank -> the top_k chunks, best first."""
    candidate_ids = [chunk_id for chunk_id, _ in hybrid_candidates(question)[:CANDIDATES]]
    scores = reranker.predict([(question, CHUNKS[chunk_id]["text"]) for chunk_id in candidate_ids])
    best_first = sorted(zip(scores, candidate_ids), reverse=True)
    return [{**CHUNKS[chunk_id], "score": round(float(score), 2)} for score, chunk_id in best_first[:top_k]]


if __name__ == "__main__":
    for chunk in search("How many casual leaves do I get in a year?"):
        print(chunk["score"], chunk["source"], "|", chunk["text"][:120].replace("\n", " "))
