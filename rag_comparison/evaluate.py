"""
EVALUATION = how good is the search of each RAG method?

Asks every test question to all 3 methods, looks at the top K chunks,
and calculates 5 standard retrieval metrics. No LLM is used, so it is free.
The results are saved in results/metrics.json (the app shows them).

Run it (takes about 5 minutes):
    python evaluate.py

The formulas follow the standard definitions:
  - Hit Rate@K ........ LlamaIndex HitRate (default)
  - MRR ............... Wikipedia "Mean reciprocal rank"
  - Precision@K ....... Wikipedia "Evaluation measures (information retrieval)"
  - Recall@K .......... Ragas context recall (reference-based, no LLM)
  - Context Precision . Ragas Context Precision@K
"""
import json
import re
import time
from pathlib import Path

import hybrid_rag
import naive_rag
import rerank_rag

METHODS = [naive_rag, hybrid_rag, rerank_rag]
TEST_FILE = Path(__file__).parent.parent / "RAG_Eval_Set_v3.jsonl"
RESULTS_FILE = Path(__file__).parent / "results" / "metrics.json"
K_VALUES = [3, 6]   # we score the top 3 and the top 6 chunks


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
    v_k = 1 if the chunk at place k is relevant. Relevant chunks at the TOP score higher."""
    total = 0.0
    for k, relevant in enumerate(relevance, start=1):
        if relevant:
            total += sum(relevance[:k]) / k          # Precision@k
    return total / sum(relevance) if any(relevance) else 0.0


# ---------------------------------------------------------------
# Run all the test questions on all the methods
# ---------------------------------------------------------------
def load_questions():
    """Only questions that HAVE an answer in the documents (the others have nothing to find)."""
    with open(TEST_FILE, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    return [q for q in questions if q["answerable"]]


def evaluate():
    questions = load_questions()
    summary = []                                       # one row per (method, K)
    per_question = [{"id": q["id"], "question": q["question"], "category": q["category"]} for q in questions]

    for method in METHODS:
        print(f"Testing {method.NAME}...")
        totals = {K: {"Hit Rate": 0, "MRR": 0, "Precision": 0, "Recall": 0, "Context Precision": 0} for K in K_VALUES}
        start = time.time()

        for q, row in zip(questions, per_question):
            chunk_texts = [chunk["text"] for chunk in method.search(q["question"], top_k=max(K_VALUES))]
            relevance_all = [is_relevant(text, q["evidence"]) for text in chunk_texts]

            for K in K_VALUES:                         # the top 3 is the start of the top 6
                relevance = relevance_all[:K]
                totals[K]["Hit Rate"] += hit_rate(relevance)
                totals[K]["MRR"] += reciprocal_rank(relevance)
                totals[K]["Precision"] += precision_at_k(relevance)
                totals[K]["Recall"] += recall_at_k(chunk_texts[:K], q["evidence"])
                totals[K]["Context Precision"] += context_precision_at_k(relevance)

            # place of the first relevant chunk in the top 6 (None = not found)
            row[method.NAME] = next((place for place, ok in enumerate(relevance_all, start=1) if ok), None)

        seconds = (time.time() - start) / len(questions)
        for K in K_VALUES:
            scores = {name: round(total / len(questions), 3) for name, total in totals[K].items()}
            summary.append({"Method": method.NAME, "K": K, **scores, "Seconds per question": round(seconds, 3)})

    results = {"test_file": TEST_FILE.name, "questions": len(questions), "summary": summary, "per_question": per_question}
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    results = evaluate()
    print(f"\nTested {results['questions']} questions\n")
    for row in results["summary"]:
        print(row)
    print("\nSaved in", RESULTS_FILE)
