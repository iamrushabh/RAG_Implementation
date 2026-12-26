"""
CHATBOT V3
1. Plan      : Gemini turns the question into 1 to 3 short search questions
2. Retrieve  : retriever_v3 runs once for each search question
3. Answer    : Gemini answers from the chunks, with [Source N]
"""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever_v3 import build_context, rerank, retrieve, source_label

PROJECT_FOLDER = Path(__file__).parent.parent.parent
LLM_MODEL = "gemini-3.5-flash-lite"
MAX_SEARCHES = 3           # search questions per user question
MAX_CHUNKS = 8             # chunks for the LLM when there are several searches
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

load_dotenv(PROJECT_FOLDER / ".env")
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ---------------------------------------------------------------
# 1. Plan the searches
# ---------------------------------------------------------------
PLAN_PROMPT = f"""Rewrite the user's question as 1 to {MAX_SEARCHES} short search queries for a document search.
- A simple question needs 1 query. Keep the user's words.
- A question with several parts needs 1 query per part.
- A follow-up question: use the chat history to make it complete.
Do not answer the question. Return only a JSON list of strings."""


def plan_searches(question, history=()):
    """history = list of (question, answer) pairs from this chat, oldest first."""
    past = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    searches = []
    for attempt in range(3):                                   # Gemini busy (429/503)? try 3 times
        try:
            response = gemini.models.generate_content(
                model=LLM_MODEL,
                contents=f"Chat history:\n{past or '(none)'}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=PLAN_PROMPT,
                    response_mime_type="application/json",     # Gemini must return JSON
                    temperature=0,
                ),
            )
            searches = [s for s in json.loads(response.text) if isinstance(s, str) and s.strip()]
            break                                              # it worked
        except Exception as error:
            busy = "429" in str(error) or "503" in str(error)
            daily_limit = "per day" in str(error).lower()          # waiting 10 seconds won't help
            if busy and not daily_limit and attempt < 2:
                print("Gemini is busy, planning again in 10 seconds...")
                time.sleep(10)
            else:
                print("Planning failed, using the question as it is:", error)
                break
    return searches[:MAX_SEARCHES] or [question]


# ---------------------------------------------------------------
# 2. Retrieve for every search, then take turns
# ---------------------------------------------------------------
def retrieve_all(searches, question=None):
    if len(searches) == 1:
        return retrieve(searches[0])

    results = [retrieve(search) for search in searches]
    found = []
    used = set()
    for place in range(max(len(r) for r in results)):          # all 1st places, then all 2nd places, ...
        for result in results:
            if place < len(result) and result[place]["chunk_id"] not in used:
                used.add(result[place]["chunk_id"])
                found.append(result[place])
    found = found[:MAX_CHUNKS]

    if question:                                               # best chunk for the REAL question first
        found = rerank(question, [chunk["chunk_id"] for chunk in found])
    return found


# ---------------------------------------------------------------
# 3. Answer
# ---------------------------------------------------------------
ANSWER_PROMPT = f"""You answer questions using only the sources given to you.
1. Use only the sources. If they do not contain the answer, reply exactly: "{NO_ANSWER}"
2. If the sources answer only part of the question, give that part and say what is missing.
3. If the sources disagree, use the most recent version.
4. If the question describes a situation or needs a calculation, apply the rules and give the final result.
5. If the answer depends on a detail the user did not give, give the answer for each case or ask for it.
6. After each fact, add its source number, like [Source 1].
7. Keep the answer short and clear."""


def ask(question, history=()):
    searches = plan_searches(question, history)
    found = retrieve_all(searches, question)
    response = gemini.models.generate_content(
        model=LLM_MODEL,
        contents=f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}\n"
                 f"(Meaning: {' | '.join(searches)})",
        config=types.GenerateContentConfig(system_instruction=ANSWER_PROMPT, temperature=0),
    )
    answer = (response.text or "").strip() or NO_ANSWER
    return {"answer": answer, "chunks": found, "searches": searches}


if __name__ == "__main__":
    history = []
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if question == "":
            break
        result = ask(question, history)
        print("\nSearches:", result["searches"])
        print("\n" + result["answer"] + "\n")
        for i, chunk in enumerate(result["chunks"], start=1):
            print(f"  [Source {i}] {source_label(chunk)}  ({chunk['score']})")
        history.append((question, result["answer"]))
