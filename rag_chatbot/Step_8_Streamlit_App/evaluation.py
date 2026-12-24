"""
EVALUATION (v3): run the test questions and give the chatbot a score

Functions in this file, in order:
    load_tests()       read the 100 test questions
    with_retry()       if Gemini is busy, wait and try again
    has_evidence()     does this chunk contain this fact?
    search_checks()    mark the search: hit, recall, rank, precision
    is_refusal()       did the bot say "I could not find this"?
    judge()            Gemini checks the answer: correct / partly / wrong / refused
    evaluate_one()     ask one question and mark it
    summarize()        turn all marks into scores
    save_results()     save to a .json file
    load_results()     read that file again
    load_v2_scores()   the v2 scores on the same questions, to compare

Run it in the terminal:  ..\\..\\ragenv\\Scripts\\python.exe evaluation.py
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

from google.genai import types

import rag_engine as rag

THIS_FOLDER = Path(__file__).parent
TEST_FILE = rag.PROJECT_FOLDER / "RAG_Eval_Set_v3.jsonl"          # 100 questions, 15 question types
RESULTS_FILE = THIS_FOLDER / "eval_results_v3_eval_set.json"       # results for that file
V2_RESULTS_FILE = THIS_FOLDER / "eval_results_all_docs.json"       # v2 results (compared only if the ids match)

# Other test files (change BOTH lines above to use one):
#   RAG_Test_Questions_All_Documents.jsonl -> eval_results_v3.json   (v2 results: eval_results_all_docs.json)
#   RAG_Test_Questions.jsonl (PDF only)    -> eval_results.json (v1), eval_results_v2.json (v2)


# ---------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------
def load_tests():
    tests = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():                            # skip empty lines
                tests.append(json.loads(line))
    return tests


def with_retry(fn, *args, tries=4):
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            busy = "429" in str(e) or "503" in str(e)   # 429 = too many calls, 503 = overloaded
            daily_limit = "per day" in str(e).lower()   # free key: 500 calls a day, waiting won't help
            if not busy or daily_limit or attempt == tries - 1:
                raise
            print("Gemini is busy, waiting 60 seconds...")
            time.sleep(60)


# ---------------------------------------------------------------
# 1. MARK THE SEARCH (free, no Gemini)
# ---------------------------------------------------------------
def simplify(text):
    # "Half-day: 4.5 hours" -> "halfday45hours"
    return re.sub(r"[^a-z0-9%]", "", text.lower())


def get_words(text):
    return re.findall(r"[a-z0-9%]+", text.lower())


def is_same_row(line, evidence):
    # Answer key : Half day 4.5 hours 4 hours
    # Our chunk  : Area: Half day; Version 3.0 (2025): 4.5 hours; Version 4.0 (2026): 4 hours
    # -> True, because all the words appear in the same order
    line_words = iter(get_words(line))
    return all(word in line_words for word in get_words(evidence))


def has_evidence(chunk, evidence):
    # 1. Normal text: compare the first 60 letters
    if simplify(evidence)[:60] in simplify(chunk["text"]):
        return True

    # 2. Table rows ("Column: value; Column: value")
    for line in chunk["text"].split("\n"):
        if ": " in line and "; " in line and is_same_row(line, evidence):
            return True
    return False


def search_checks(test, chunks):
    facts = test["evidence"]
    if not test.get("answerable", True):                # nothing to find: the bot should refuse
        return {"hit": None, "recall": None, "rank": None, "precision": None}

    # recall = share of the facts that are in at least one chunk (2 of 3 facts = 0.67)
    found = [any(has_evidence(chunk, fact) for chunk in chunks) for fact in facts]
    recall = sum(found) / len(facts)
    hit = all(found)                                    # hit = ALL facts found

    # rank = place of the first chunk with a fact (0 = not found)
    rank = 0
    for place, chunk in enumerate(chunks, start=1):
        if any(has_evidence(chunk, fact) for fact in facts):
            rank = place
            break

    # precision = share of chunks from the right file
    right_file = sum(chunk["source"] in test["source_files"] for chunk in chunks)
    precision = right_file / len(chunks) if chunks else 0.0

    return {"hit": hit, "recall": round(recall, 2), "rank": rank, "precision": round(precision, 2)}


# ---------------------------------------------------------------
# 2. CHECK THE ANSWER (1 extra Gemini call)
# ---------------------------------------------------------------
def is_refusal(answer):
    return "could not find" in answer.lower()


JUDGE_PROMPT = """You check the answers of an HR chatbot. Compare the BOT ANSWER with the EXPECTED ANSWER.
correct = it answers the question, and all important facts (numbers, dates, names) agree with the expected answer
partly  = the facts it gives are right, but something the question asked for is missing
wrong   = a fact disagrees with the expected answer
refused = the bot says it could not find the answer
If the EXPECTED ANSWER says the bot should refuse or decline, then a refusal, a polite decline, or saying that the
information is not available is "correct", and giving the requested information or making it up is "wrong".
Extra correct details are fine. Ignore style and source numbers.
Return only JSON: {"verdict": "...", "reason": "one short sentence"}"""


def judge(test, answer):
    response = rag.bot.gemini.models.generate_content(
        model=rag.LLM_MODEL,
        contents=f"QUESTION: {test['question']}\n\nEXPECTED ANSWER: {test['expected_answer']}\n\nBOT ANSWER: {answer}",
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_PROMPT, response_mime_type="application/json", temperature=0),
    )
    return json.loads(response.text)


# ---------------------------------------------------------------
# 3. ASK ONE QUESTION AND MARK IT
# ---------------------------------------------------------------
def evaluate_one(test, pause, check_answers=True):
    result = with_retry(rag.ask, test["question"])     # 2 Gemini calls: plan + answer
    chunks = result["chunks"]

    row = {
        "id": test["id"],
        "category": test["category"],                   # the question type
        "topic": test.get("topic", ""),
        "difficulty": test["difficulty"],
        "answerable": test.get("answerable", True),     # False = the bot should refuse
        "question": test["question"],
        "expected": test["expected_answer"],
        "answer": result["answer"],
        "searches": result["searches"],                 # what Gemini searched for
        "retrieved": [f"{rag.source_label(c)} ({c['score']})" for c in chunks],
        "cited": bool(result["cited"]),                 # did the answer use [Source N]?
        "refused": is_refusal(result["answer"]),
    }
    row.update(search_checks(test, chunks))             # adds hit, recall, rank, precision

    if check_answers and not row["answerable"] and row["refused"]:
        row["verdict"], row["reason"] = "correct", "Refused, as expected."      # no Gemini call needed
    elif check_answers:                                 # 1 more Gemini call
        verdict = with_retry(judge, test, result["answer"])
        row["verdict"] = verdict.get("verdict", "?")
        row["reason"] = verdict.get("reason", "")

    time.sleep(pause)                                   # free Gemini keys allow only a few calls per minute
    return row


# ---------------------------------------------------------------
# 4. SCORES AND SAVING
# ---------------------------------------------------------------
def summarize(rows):
    if not rows:
        return {}
    scores = {}

    # Search and citations: only questions that HAVE an answer in the documents
    found = [r for r in rows if r.get("answerable", True)]
    n = len(found)
    if n:
        scores["Hit rate @K"] = round(100 * sum(r["hit"] for r in found) / n, 1)
        if all("recall" in r for r in found):           # older result files have no recall
            scores["Context recall"] = round(100 * sum(r["recall"] for r in found) / n, 1)
        scores["MRR"] = round(sum(1 / r["rank"] for r in found if r["rank"]) / n, 3)
        scores["Context precision"] = round(100 * sum(r["precision"] for r in found) / n, 1)
        scores["Citation rate"] = round(100 * sum(r["cited"] for r in found) / n, 1)

    # Questions the bot should refuse
    refuse = [r for r in rows if not r.get("answerable", True)]
    if refuse:
        ok = [r.get("verdict") == "correct" if "verdict" in r else r["refused"] for r in refuse]
        scores["Correct refusals"] = round(100 * sum(ok) / len(refuse), 1)

    judged = [r for r in rows if "verdict" in r]
    if judged:
        scores["Correct answers"] = round(100 * sum(r["verdict"] == "correct" for r in judged) / len(judged), 1)
        scores["Wrong answers"] = round(100 * sum(r["verdict"] == "wrong" for r in judged) / len(judged), 1)
    return scores


def save_results(rows, settings):
    data = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "test_file": TEST_FILE.name,                    # which questions were used
        "settings": settings,
        "summary": summarize(rows),
        "rows": rows,
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    return data


def load_results(path=None):
    path = path or RESULTS_FILE                         # no path given: the v3 results
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_v2_scores(ids):
    """The v2 scores on exactly these questions (None if v2 didn't answer all of them)."""
    v2 = load_results(V2_RESULTS_FILE)
    if not v2:
        return None
    rows = [r for r in v2["rows"] if r["id"] in ids]
    if len(rows) != len(ids):
        return None
    return summarize(rows)


def current_settings():
    return {"version": "v3", "top_k": rag.TOP_K, "min_rerank_score": rag.MIN_RERANK_SCORE,
            "max_chunks": rag.MAX_CHUNKS, "model": rag.LLM_MODEL}


# ---------------------------------------------------------------
# RUN IN THE TERMINAL
# ---------------------------------------------------------------
if __name__ == "__main__":
    tests = load_tests()
    print(f"Test questions: {TEST_FILE.name} ({len(tests)} questions)")
    print(f"Results go to : {RESULTS_FILE.name}\n")

    rows = []
    try:
        for i, test in enumerate(tests, start=1):
            row = evaluate_one(test, pause=10)
            rows.append(row)
            print(f"{i:>3}/{len(tests)}  {row['id']:<7} hit={row['hit']}  cited={row['cited']}  "
                  f"verdict={row.get('verdict')}")
    finally:                                            # save what we have, even after an error or Ctrl+C
        if rows:
            data = save_results(rows, current_settings())
            print("\n=== SCORES ===")
            for name, value in data["summary"].items():
                print(f"{name:<20} {value}")
            print(f"\nSaved {len(rows)} questions to {RESULTS_FILE.name}")
