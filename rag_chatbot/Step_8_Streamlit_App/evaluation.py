"""
RAG EVALUATION
--------------
For every question in test_set.json we measure the two halves of RAG:

RETRIEVAL (free, no LLM)                     | ANSWER (uses Gemini)
- hit      : right fact in the top-K chunks? | - correct  : answer contains the expected fact (text check)
- rank     : at which position? (for MRR)    | - judge    : LLM-as-a-judge, 3 yes/no checks (the "RAG triad"):
- precision: share of chunks from the        |      correct   - gives the right information
             expected file(s)                |      faithful  - every claim is supported by the chunks (no hallucination)
                                             |      relevant  - actually answers the question
                                             | - cited    : answer has [Source N]
                                             | - honest   : unanswerable question -> "I could not find this..."

Run it from the app (Evaluation tab) or from the terminal:
    ..\\..\\ragenv\\Scripts\\python.exe evaluation.py
"""
import json
import time
from datetime import datetime
from pathlib import Path

from google.genai import types

import rag_engine as rag

THIS_FOLDER = Path(__file__).parent
TEST_FILE = THIS_FOLDER / "test_set.json"
RESULTS_FILE = THIS_FOLDER / "eval_results.json"

JUDGE_PROMPT = """You are a strict grader for an HR chatbot that must answer ONLY from the given sources.

Question: {question}
Expected fact (the correct answer must include this): {expected}

Sources the chatbot was given:
{context}

Chatbot answer:
{answer}

Grade three things, each true or false:
- correct:  the answer gives the expected fact (different wording is fine).
- faithful: every claim in the answer is supported by the sources above (nothing made up).
- relevant: the answer actually addresses the question.

Reply with JSON only, like: {{"correct": true, "faithful": true, "relevant": true, "reason": "one short sentence"}}"""


def with_retry(fn, *args, tries=4):
    """Call fn; if Gemini says '429' (too many requests), wait a minute and try again."""
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            if "429" not in str(e) or attempt == tries - 1:
                raise
            print("Rate limit hit, waiting 60 seconds...")
            time.sleep(60)


def load_tests():
    return json.load(open(TEST_FILE, encoding="utf-8"))


# ---------------------------------------------------------------
# Retrieval checks (no LLM)
# ---------------------------------------------------------------
def retrieval_checks(test, chunks):
    expected_files = test["sources"]
    fact = test["answer_contains"].lower()

    rank = 0                                     # 0 = not found
    for i, chunk in enumerate(chunks, start=1):
        if chunk["source"] in expected_files and fact in chunk["text"].lower():
            rank = i
            break

    from_expected = sum(chunk["source"] in expected_files for chunk in chunks)
    precision = from_expected / len(chunks) if chunks else 0.0
    return {"hit": rank > 0, "rank": rank, "precision": round(precision, 2)}


# ---------------------------------------------------------------
# LLM-as-a-judge
# ---------------------------------------------------------------
def judge(question, expected, chunks, answer, llm, model):
    prompt = JUDGE_PROMPT.format(
        question=question, expected=expected,
        context=rag.build_context(chunks) or "(no sources)", answer=answer,
    )
    response = llm.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    try:
        verdict = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        verdict = {}
    return {
        "judge_correct": bool(verdict.get("correct", False)),
        "faithful": bool(verdict.get("faithful", False)),
        "relevant": bool(verdict.get("relevant", False)),
        "judge_reason": verdict.get("reason", "judge reply was not valid JSON"),
    }


# ---------------------------------------------------------------
# Evaluate one question
# ---------------------------------------------------------------
def evaluate_one(test, embedder, collection, llm, top_k, min_score, model, pause):
    result = with_retry(rag.ask, test["question"], embedder, collection, llm, top_k, min_score, model)
    answer, chunks = result["answer"], result["chunks"]
    used_llm = bool(chunks)                      # no chunks -> no LLM call was made

    row = {
        "id": test["id"], "type": test["type"], "question": test["question"],
        "expected": test["answer_contains"], "answer": answer,
        "retrieved": [f"{c['source']} p{c['page']} ({c['score']})" for c in chunks],
    }

    if test["type"] == "unanswerable":
        row["honest"] = rag.NO_ANSWER.lower() in answer.lower()
        row["nothing_retrieved"] = not chunks
        return row

    row.update(retrieval_checks(test, chunks))
    row["correct"] = test["answer_contains"].lower() in answer.lower()
    row["cited"] = bool(result["cited"])

    if not used_llm:                             # nothing retrieved -> nothing to judge
        row.update({"judge_correct": False, "faithful": False, "relevant": False,
                    "judge_reason": "No chunk passed MIN_SCORE, so the bot said it doesn't know."})
        return row

    time.sleep(pause)                            # stay under the free-tier rate limit
    row.update(with_retry(judge, test["question"], test["answer_contains"], chunks, answer, llm, model))
    time.sleep(pause)
    return row


# ---------------------------------------------------------------
# Summary scores
# ---------------------------------------------------------------
def summarize(rows):
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    def pct(items, key):
        return round(100 * sum(r[key] for r in items) / len(items), 1) if items else None

    n = len(answerable)
    return {
        "Hit rate @K": pct(answerable, "hit"),
        "MRR": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / n, 3) if n else None,
        "Context precision": round(100 * sum(r["precision"] for r in answerable) / n, 1) if n else None,
        "Correct (text check)": pct(answerable, "correct"),
        "Correct (LLM judge)": pct(answerable, "judge_correct"),
        "Faithfulness": pct(answerable, "faithful"),
        "Answer relevance": pct(answerable, "relevant"),
        "Citation rate": pct(answerable, "cited"),
        "Honest refusals": pct(unanswerable, "honest"),
    }


def save_results(rows, settings):
    data = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "settings": settings,
        "summary": summarize(rows),
        "rows": rows,
    }
    json.dump(data, open(RESULTS_FILE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return data


def load_results():
    if RESULTS_FILE.exists():
        return json.load(open(RESULTS_FILE, encoding="utf-8"))
    return None


# ---------------------------------------------------------------
# Terminal version
# ---------------------------------------------------------------
if __name__ == "__main__":
    embedder, collection, llm = rag.load_embedder(), rag.load_collection(), rag.load_llm()
    tests = load_tests()
    rows = []
    for t in tests:
        row = evaluate_one(t, embedder, collection, llm, rag.TOP_K, rag.MIN_SCORE, rag.LLM_MODEL, pause=5)
        rows.append(row)
        print(f"{row['id']} {row['type']:<12} {row['question'][:60]}")
    data = save_results(rows, {"top_k": rag.TOP_K, "min_score": rag.MIN_SCORE, "model": rag.LLM_MODEL})
    print("\n=== SCORES ===")
    for name, value in data["summary"].items():
        print(f"{name:<22} {value}")
    print(f"\nSaved to {RESULTS_FILE.name}")
