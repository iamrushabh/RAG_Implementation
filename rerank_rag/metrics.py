"""
STEP 4: METRICS = how good is the search?  (the SAME file as naive_rag and hybrid_rag, to compare fairly)

Asks every test question, looks at the top K chunks, and calculates
5 standard retrieval metrics. No LLM is used, so it is free.

Run it:
    python metrics.py

The formulas follow the standard definitions:
  - Hit Rate@K ........ LlamaIndex HitRate (default)
  - MRR ............... Wikipedia "Mean reciprocal rank"
  - Precision@K ....... Wikipedia "Evaluation measures (information retrieval)"
  - Recall@K .......... Ragas context recall (reference-based, no LLM)
  - Context Precision . Ragas Context Precision@K
"""
import json
import re
from pathlib import Path

from retriever import search

TEST_FILE = Path(__file__).parent.parent / "RAG_Eval_Set_v3.jsonl"
K = 3    # how many chunks we look at (the same as TOP_K in retriever.py)


# ---------------------------------------------------------------
# Which chunks are relevant?
# ---------------------------------------------------------------
# Each test question has "evidence": the exact sentences from the documents
# that prove the answer. A chunk is RELEVANT if it contains one of them.

def simplify(text):
    """Lowercase, keep only letters and digits (so spaces and line breaks don't matter)."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def contains_fact(chunk_text, fact):
    """True if the chunk contains this evidence sentence (first 60 letters are compared)."""
    return simplify(fact)[:60] in simplify(chunk_text)


def is_relevant(chunk_text, facts):
    return any(contains_fact(chunk_text, fact) for fact in facts)


# ---------------------------------------------------------------
# The 5 metrics (one question at a time)
# ---------------------------------------------------------------
# "relevance" is a list like [False, True, False]:
# was the chunk at place 1, 2, 3 relevant?

def hit_rate(relevance):
    """1 if AT LEAST ONE of the top K chunks is relevant, else 0."""
    return 1.0 if any(relevance) else 0.0


def reciprocal_rank(relevance):
    """1 / (place of the FIRST relevant chunk). 0 if none is relevant."""
    for place, relevant in enumerate(relevance, start=1):
        if relevant:
            return 1 / place
    return 0.0


def precision_at_k(relevance):
    """Relevant chunks in the top K / number of chunks retrieved."""
    return sum(relevance) / len(relevance)


def recall_at_k(chunk_texts, facts):
    """Evidence sentences found in the top K / all evidence sentences."""
    found = [any(contains_fact(text, fact) for text in chunk_texts) for fact in facts]
    return sum(found) / len(facts)


def context_precision_at_k(relevance):
    """Ragas: sum of (Precision@k x v_k) for k = 1..K, divided by the number of relevant chunks.
    v_k = 1 if the chunk at place k is relevant. Relevant chunks at the TOP score higher.
    0 if no chunk is relevant."""
    total = 0.0
    for k, relevant in enumerate(relevance, start=1):
        if relevant:
            total += sum(relevance[:k]) / k          # Precision@k
    return total / sum(relevance) if any(relevance) else 0.0


# ---------------------------------------------------------------
# Run all the test questions
# ---------------------------------------------------------------
def load_questions():
    """Only questions that HAVE an answer in the documents (the others have nothing to find)."""
    with open(TEST_FILE, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    return [q for q in questions if q["answerable"]]


def evaluate():
    questions = load_questions()
    totals = {"Hit Rate@K": 0, "MRR": 0, "Precision@K": 0, "Recall@K": 0, "Context Precision@K": 0}

    for q in questions:
        chunk_texts = [chunk["text"] for chunk in search(q["question"], top_k=K)]
        relevance = [is_relevant(text, q["evidence"]) for text in chunk_texts]

        totals["Hit Rate@K"] += hit_rate(relevance)
        totals["MRR"] += reciprocal_rank(relevance)
        totals["Precision@K"] += precision_at_k(relevance)
        totals["Recall@K"] += recall_at_k(chunk_texts, q["evidence"])
        totals["Context Precision@K"] += context_precision_at_k(relevance)

    # The final score = the average over all questions
    return {name: total / len(questions) for name, total in totals.items()}, len(questions)


if __name__ == "__main__":
    scores, count = evaluate()
    print(f"\nTested {count} questions, K = {K}\n")
    for name, value in scores.items():
        print(f"  {name:22} {value:.3f}")
