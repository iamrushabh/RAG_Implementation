"""
RAG EVALUATION
--------------
Test questions: RAG_Test_Questions.jsonl (in the Tech_Nova_Solutions folder), one question per line.

The chatbot only gets the QUESTION. Everything else in the file is the answer key, used for marking:
    source_files     -> which PDF has the answer
    evidence         -> the exact sentence(s) from the PDF that contain the answer
    expected_answer  -> the correct answer, in full

For every question we mark the two halves of RAG:

1. SEARCH (free, no LLM)
   - hit       : did the retrieved chunks contain ALL the evidence sentences?
   - rank      : position of the first chunk that has evidence (1 = top). Used for MRR.
   - precision : share of retrieved chunks that come from the right PDF(s)

2. ANSWER (one Gemini call per question: the chatbot writing its answer)
   - cited     : does the answer say where it came from, like [Source 1]?
   - Correctness is checked by YOU: the app shows the expected answer next to the
     bot's answer for every question. There is no LLM judge.

Run it from the app (Evaluation page) or from the terminal:
    ..\\..\\ragenv\\Scripts\\python.exe evaluation.py
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import rag_engine as rag

THIS_FOLDER = Path(__file__).parent
TEST_FILE = rag.PROJECT_FOLDER / "RAG_Test_Questions.jsonl"
RESULTS_FILE = THIS_FOLDER / "eval_results.json"

# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def with_retry(fn, *args, tries=4):
    """Call fn. If Gemini is busy (429 = too many requests, 503 = overloaded), wait a minute and try again."""
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            busy = "429" in str(e) or "503" in str(e)
            if not busy or attempt == tries - 1:
                raise
            print("Gemini is busy, waiting 60 seconds...")
            time.sleep(60)


def load_tests():
    """Read the .jsonl file: every line is one question."""
    tests = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tests.append(json.loads(line))
    return tests


def simplify(text):
    """Lowercase and keep only letters, digits and %, so spaces, line breaks and punctuation don't matter."""
    return re.sub(r"[^a-z0-9%]", "", text.lower())


# ---------------------------------------------------------------
# 1. Search checks (no LLM)
# ---------------------------------------------------------------
def has_evidence(chunk, evidence):
    # We compare the first 60 letters of the evidence: enough to be sure it's the
    # same sentence, and it still matches when a chunk cuts the sentence at the end.
    return simplify(evidence)[:60] in simplify(chunk["text"])


def search_checks(test, chunks):
    evidence_list = test["evidence"]

    # hit: every evidence sentence is in at least one retrieved chunk
    hit = all(any(has_evidence(c, ev) for c in chunks) for ev in evidence_list)

    # rank: position of the first chunk that has any evidence (0 = none found)
    rank = 0
    for position, chunk in enumerate(chunks, start=1):
        if any(has_evidence(chunk, ev) for ev in evidence_list):
            rank = position
            break

    # precision: how many retrieved chunks come from the right PDF(s)
    from_right_file = sum(c["source"] in test["source_files"] for c in chunks)
    precision = from_right_file / len(chunks) if chunks else 0.0

    return {"hit": hit, "rank": rank, "precision": round(precision, 2)}


# ---------------------------------------------------------------
# Evaluate one question
# ---------------------------------------------------------------
def evaluate_one(test, embedder, collection, llm, top_k, min_score, model, pause):
    # The chatbot gets ONLY the question
    result = with_retry(rag.ask, test["question"], embedder, collection, llm, top_k, min_score, model)
    answer, chunks = result["answer"], result["chunks"]

    row = {
        "id": test["id"],
        "category": test["category"],
        "difficulty": test["difficulty"],
        "question": test["question"],
        "expected": test["expected_answer"],
        "answer": answer,
        "retrieved": [f"{c['source']} p{c['page']} ({c['score']})" for c in chunks],
    }

    # 1. Mark the search
    row.update(search_checks(test, chunks))

    # 2. Mark the answer (correctness: you check it by hand in the app)
    row["cited"] = bool(result["cited"])

    if chunks:                                   # Gemini was called only if something was found
        time.sleep(pause)                        # free Gemini keys allow only a few calls per minute
    return row


# ---------------------------------------------------------------
# Report card
# ---------------------------------------------------------------
def summarize(rows):
    n = len(rows)
    if n == 0:
        return {}

    def percent(key):
        return round(100 * sum(r[key] for r in rows) / n, 1)

    return {
        "Hit rate @K": percent("hit"),
        "MRR": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "Context precision": round(100 * sum(r["precision"] for r in rows) / n, 1),
        "Citation rate": percent("cited"),
    }


def save_results(rows, settings):
    data = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "settings": settings,
        "summary": summarize(rows),
        "rows": rows,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    return data


def load_results():
    if not RESULTS_FILE.exists():
        return None
    with open(RESULTS_FILE, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------
# Terminal version
# ---------------------------------------------------------------
if __name__ == "__main__":
    embedder, collection, llm = rag.load_embedder(), rag.load_collection(), rag.load_llm()
    settings = {"top_k": rag.TOP_K, "min_score": rag.MIN_SCORE, "model": rag.LLM_MODEL}
    tests = load_tests()
    rows = []
    try:
        for i, t in enumerate(tests, start=1):
            row = evaluate_one(t, embedder, collection, llm, rag.TOP_K, rag.MIN_SCORE, rag.LLM_MODEL, pause=5)
            rows.append(row)
            marks = "  ".join(("OK " if row[k] else "X  ") + k for k in ["hit", "cited"])
            print(f"{i:>3}/{len(tests)}  {row['id']:<7} {marks}")
    finally:
        # Save whatever we have, even if it stopped halfway (error or Ctrl+C)
        if rows:
            data = save_results(rows, settings)
            print("\n=== SCORES ===")
            for name, value in data["summary"].items():
                print(f"{name:<20} {value}")
            print(f"\nSaved {len(rows)} questions to {RESULTS_FILE.name}")
